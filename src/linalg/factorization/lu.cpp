#include "linalg/matrix_ops.hpp"
#include "exact_factor.hpp"
#include "linalg/structure.hpp"
#include "core/backend/simd/features.hpp"
#include "kernels/lu_panel.hpp"
#include "kernels/update.hpp"
#include "determinant.hpp"
#include "tridiagonal.hpp"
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

namespace {
template <Real T> auto square_buffer(MatrixView<T> a) {
    if (a.rows() != a.cols()) throw ShapeError("expected a square matrix");
    return detail::MatrixAccess::output<double>(a.rows(), a.cols());
}

template <Real T> void prepare(MatrixView<T> a, double* original, double* work, double* peaks) {
    const auto n = a.rows();
#ifdef RADIX_HAS_FMA
    if (n >= 8 && backend::use_fma()) {
        if (!detail::simd::prepare_lu256(a, original, work, peaks))
            throw std::invalid_argument("expected finite matrix entries");
        return;
    }
#endif
    for (std::size_t i = 0; i < n; ++i) {
        double peak = 0;
        for (std::size_t j = 0; j < n; ++j) {
            const double x = detail::finite_entry(a(i, j));
            original[i * n + j] = work[i * n + j] = x;
            peak = std::max(peak, std::abs(x));
        }
        peaks[i] = peak;
    }
}

bool weak_diagonal(MatrixView<double> a, const double* peaks, const std::size_t* permutation) {
    const auto n = a.rows();
#ifdef RADIX_HAS_FMA
    if (n >= 8 && backend::use_fma()) return detail::simd::weak_diagonal256(a, peaks, permutation);
#endif
    bool weak = false;
    for (std::size_t i = 0; i < n; ++i) {
        double peak = peaks[permutation[i]];
        for (auto j = i; j < n; ++j) {
            const auto x = std::abs(a(i, j));
            if (!std::isfinite(x)) throw LinAlgError("overflow during LU factorization");
            peak = std::max(peak, x);
        }
        weak |= std::abs(a(i, i)) <= peak * 0x1p-30;
    }
    return weak;
}
} // namespace

template <Real T>
LUFactor::LUFactor(MatrixView<T> a)
    : original_(square_buffer(a)), packed_(detail::MatrixAccess::output<double>(a.rows(), a.cols())),
      permutation_(a.rows()), shifts_(a.rows()) {
    auto peaks = memory::detail::BufferAccess::output<double>(a.rows());
    prepare(a, original_.data(), packed_.data(), peaks.data());
    std::iota(permutation_.begin(), permutation_.end(), std::size_t{});
    factor(peaks);
}

void LUFactor::factor(Buffer<double>& peaks) {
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
    // Keep headroom for elimination at the ends of the binary64 range.
    // Power-of-two row scaling is exact. Avoid shifting out a small entry.
    const auto [low, high] = std::minmax_element(peaks.begin(), peaks.end());
    if (n <= 4096 && *low > 0x1p-400 && *high < 0x1p400 && *low < *high * 0x1p-20)
        balanced_ = std::make_shared<Balanced>();
    for (std::size_t i = 0; i < n; ++i) {
        const double peak = peaks[i];
        if (peak == 0 || (!balanced_ && peak <= 0x1p480 && peak >= 0x1p-480)) continue;
        int shift = -std::ilogb(peak);
        if (shift < 0) {
            double smallest = peak;
            for (double x : original.row(i))
                if (x != 0) smallest = std::min(smallest, std::abs(x));
            shift = std::max(shift, std::min(0, -1022 - std::ilogb(smallest)));
        }
        shifts_[i] = shift;
        peaks[i] = std::scalbn(peak, shift);
        if (shift <= 1023) {
            const auto d = std::scalbn(1., shift);
            for (std::size_t j = 0; j < n; ++j) packed_(i, j) *= d;
        } else
            for (std::size_t j = 0; j < n; ++j) packed_(i, j) = std::scalbn(packed_(i, j), shift);
    }

    tridiagonal_ = detail::strong_tridiagonal(original);
    if (tridiagonal_ && detail::factor_tridiagonal(packed_)) return;

    // Factor the panel with partial pivoting. Apply each swap across the
    // entire row, including the multipliers from earlier panels.
    // Small matrices spend more of their work in the panel. A narrower
    // panel leaves more entries for the rectangular update.
    const std::size_t width = n < 64 ? 8 : n < 640 ? 16 : 32;
    detail::PanelFn panel = nullptr;
#ifdef RADIX_HAS_AVX512
    if (backend::use_avx512()) panel = detail::panel512;
#endif
#ifdef RADIX_HAS_FMA
    if (!panel && backend::use_fma()) panel = detail::panel256;
#endif
    constexpr std::size_t panel_min = 16;
    const auto pitch = (n + 15) / 8 * 8;
    Buffer<double> scratch;
    if (panel && n >= panel_min) scratch = memory::detail::BufferAccess::output<double>(width * pitch);
    for (std::size_t first = 0; first < n; first += width) {
        const auto end = std::min(n, first + width);
        if (panel && n - first >= panel_min) {
            parity_ *= panel({data, scratch.data(), permutation_.data(), n, first, end, pitch});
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
    if (weak_diagonal(packed_.view(), peaks.data(), permutation_.data())) {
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

template LUFactor::LUFactor(MatrixView<float>);
template LUFactor::LUFactor(MatrixView<double>);

} // namespace radix::linalg
