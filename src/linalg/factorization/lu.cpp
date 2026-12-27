#include "linalg/matrix_ops.hpp"
#include "exact_factor.hpp"
#include "linalg/structure.hpp"
#include "core/backend/simd/features.hpp"
#include "kernels/lu_panel.hpp"
#include "core/numeric/accumulator.hpp"
#include <radix/core/execution.hpp>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>

namespace radix::linalg {
namespace detail {
namespace {
void update_scalar(Update u) noexcept {
    for (std::size_t i = 0; i < u.rows; ++i)
        for (std::size_t k = 0; k < u.depth; ++k)
            for (std::size_t j = 0; j < u.cols; ++j) {
                auto& v = u.c[i * u.ldc + j];
                v = std::fma(-u.a[i * u.lda + k], u.b[k * u.ldb + j], v);
            }
}
} // namespace

UpdateFn update_kernel() noexcept {
#ifdef RADIX_HAS_AVX512
    if (backend::use_avx512()) return update512;
#endif
#ifdef RADIX_HAS_FMA
    if (backend::use_fma()) return update256;
#endif
    return update_scalar;
}
} // namespace detail

template <Real T>
LUFactor::LUFactor(MatrixView<T> a)
    : original_(detail::square_copy(a)), packed_(original_), permutation_(a.rows()), shifts_(a.rows()) {
    std::iota(permutation_.begin(), permutation_.end(), std::size_t{});
    factor();
}

void LUFactor::factor() {
    const auto n = size();
    const auto original = original_.view();
    diagonal_ = detail::diagonal(original);
    if (diagonal_) {
        for (std::size_t i = 0; i < n; ++i)
            if (original(i, i) == 0) parity_ = 0;
        return;
    }
    const auto update = detail::update_kernel();
    auto* const data = packed_.data();
    auto peaks = memory::detail::BufferAccess::output<double>(n);
    // Keep headroom for elimination at the ends of the binary64 range.
    // Power-of-two row scaling is exact. Avoid shifting out a small entry.
    for (std::size_t i = 0; i < n; ++i) {
        double peak = 0;
        for (double x : original.row(i)) peak = std::max(peak, std::abs(x));
        peaks[i] = peak;
        if (peak == 0 || (peak <= 0x1p480 && peak >= 0x1p-480)) continue;
        int shift = -std::ilogb(peak);
        if (shift < 0) {
            for (double x : original.row(i))
                if (x != 0) shift = std::max(shift, std::min(0, -1022 - std::ilogb(std::abs(x))));
        }
        shifts_[i] = shift;
        peaks[i] = std::scalbn(peak, shift);
        for (std::size_t j = 0; j < n; ++j) packed_(i, j) = std::scalbn(packed_(i, j), shift);
    }

    // Factor the panel with partial pivoting. Apply each swap across the
    // entire row, including the multipliers from earlier panels.
    // Small matrices spend more of their work in the panel. A narrower
    // panel leaves more entries for the rectangular update.
    const std::size_t width = n < 160 ? 16 : 32;
    detail::PanelFn panel = nullptr;
#ifdef RADIX_HAS_AVX512
    if (backend::use_avx512()) panel = detail::panel512;
#endif
#ifdef RADIX_HAS_FMA
    if (!panel && backend::use_fma()) panel = detail::panel256;
#endif
    const auto pitch = (n + 15) / 8 * 8;
    Buffer<double> scratch;
    if (panel && n >= 64) scratch = memory::detail::BufferAccess::output<double>(width * pitch);
    for (std::size_t first = 0; first < n; first += width) {
        const auto end = std::min(n, first + width);
        if (panel && n - first >= 64) {
            parity_ *= panel({data, scratch.data(), permutation_.data(), n, first, end, pitch, update});
        } else {
            for (auto j = first; j < end; ++j) {
                auto pivot = j;
                double largest = 0;
                for (auto i = j; i < n; ++i) {
                    const auto magnitude = std::abs(packed_(i, j));
                    if (magnitude > largest) {
                        largest = magnitude;
                        pivot = i;
                    }
                }
                if (!std::isfinite(largest)) throw LinAlgError("overflow during LU factorization");
                if (largest == 0) {
                    parity_ = 0;
                    continue; // zero column below the diagonal, no division
                }
                if (pivot != j) {
                    std::swap_ranges(data + j * n, data + (j + 1) * n, data + pivot * n);
                    std::swap(permutation_[j], permutation_[pivot]);
                    parity_ = -parity_;
                }
                const auto diagonal = packed_(j, j);
                for (auto i = j + 1; i < n; ++i) packed_(i, j) /= diagonal;
                if (j + 1 < end && j + 1 < n)
                    update({n - j - 1, end - j - 1, 1, &packed_(j + 1, j + 1), &packed_(j + 1, j),
                            &packed_(j, j + 1), n, n, n});
            }
        }
        if (end == n) break;
        // U12 = inv(L11) A12, then the trailing Schur complement.
        for (auto i = first + 1; i < end; ++i)
            update(
                {1, n - end, i - first, &packed_(i, end), &packed_(i, first), &packed_(first, end), n, n, n});
        constexpr std::size_t chunk = 32;
        const auto tail = n - end;
        const auto blocks = (tail + chunk - 1) / chunk;
        const auto workers = tail * tail / (32768 / width);
        execution::parallel_for(blocks, workers, [&](std::size_t task) {
            const auto i = end + task * chunk;
            update({std::min(chunk, n - i), tail, width, &packed_(i, end), &packed_(i, first),
                    &packed_(first, end), n, n, n});
        });
    }
    bool weak = false;
    for (std::size_t i = 0; i < n; ++i) {
        double peak = peaks[permutation_[i]];
        for (auto j = i; j < n; ++j) {
            const auto x = std::abs(packed_(i, j));
            if (!(x <= std::numeric_limits<double>::max()))
                throw LinAlgError("overflow during LU factorization");
            peak = std::max(peak, x);
        }
        weak |= std::abs(packed_(i, i)) <= peak * 0x1p-30;
    }
    if (weak) {
        // A tiny pivot can occur both in a nonsingular matrix and after
        // cancellation of a rounded multiplier in an exactly singular one.
        exact_ = detail::ExactFactor::attempt(original);
        if (exact_)
            parity_ = exact_->logarithm.first;
        else if (parity_ &&
                 (detail::proportional_pair(original, false) || detail::proportional_pair(original, true)))
            parity_ = 0;
    }
}

Matrix<double> LUFactor::lower() const {
    Matrix<double> lower(size(), size());
    for (std::size_t i = 0; i < size(); ++i) {
        lower(i, i) = 1;
        for (std::size_t j = 0; j < i; ++j)
            lower(i, j) = std::scalbn(packed_(i, j), shifts_[permutation_[j]] - shifts_[permutation_[i]]);
    }
    return lower;
}

Matrix<double> LUFactor::upper() const {
    Matrix<double> upper(size(), size());
    for (std::size_t i = 0; i < size(); ++i)
        for (auto j = i; j < size(); ++j) upper(i, j) = std::scalbn(packed_(i, j), -shifts_[permutation_[i]]);
    return upper;
}

double LUFactor::det() const noexcept {
    if (!size()) return 1;
    if (exact_) return exact_->determinant;
    if (singular()) return 0;
    double m = parity_;
    std::int64_t e = 0;
    for (std::size_t i = 0; i < size(); ++i) {
        int exp, carry;
        m = std::frexp(m * std::frexp(packed_(i, i), &exp), &carry);
        e += exp + carry - shifts_[i];
    }
    return std::scalbn(m, static_cast<int>(std::clamp<std::int64_t>(e, -4096, 4096)));
}

std::pair<int, double> LUFactor::slogdet() const noexcept {
    if (!size()) return {1, 0};
    if (exact_) return exact_->logarithm;
    if (singular()) return {0, -std::numeric_limits<double>::infinity()};
    int sign = parity_;
    std::int64_t e = 0;
    numeric::Accumulator<double> logs;
    for (std::size_t i = 0; i < size(); ++i) {
        const auto x = packed_(i, i);
        if (x < 0) sign = -sign;
        int exp;
        double m = std::frexp(std::abs(x), &exp);
        if (m < 0x1.6a09e667f3bcdp-1) {
            m *= 2;
            --exp;
        }
        e += exp - shifts_[i];
        logs.add(std::log(m));
    }
    // Sum the binary exponents as integers before taking logarithms.
    logs.product(static_cast<double>(e), 0x1.62e42fefa39efp-1);
    logs.product(static_cast<double>(e), 0x1.abc9e3b39803fp-56);
    return {sign, logs.approximate()};
}

template LUFactor::LUFactor(MatrixView<float>);
template LUFactor::LUFactor(MatrixView<double>);

} // namespace radix::linalg
