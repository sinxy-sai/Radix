#include "substitution.hpp"
#include "columns.hpp"
#include "kernels/update.hpp"
#include "core/memory/matrix_access.hpp"
#include <radix/core/traits.hpp>
#include <radix/core/workspace.hpp>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace radix::linalg::detail {
namespace {
// A rare triangular solve can overflow in Db or Ly even if its final
// solution is finite. Keep a separate exponent for each intermediate.
class ExtendedValue {
    double fraction_{};
    std::int64_t exponent_{};

    void set(double value, std::int64_t scale) noexcept {
        int power;
        fraction_ = std::frexp(value, &power);
        exponent_ = scale + power;
    }

public:
    ExtendedValue(double value, int scale) noexcept { set(value, scale); }

    void subtract_product(double a, const ExtendedValue& x) noexcept {
        int power;
        const auto factor = std::frexp(a, &power);
        if (factor == 0 || x.fraction_ == 0) {
            if (fraction_ == 0) fraction_ = std::fma(-factor, x.fraction_, fraction_);
            return;
        }
        const auto product = x.exponent_ + power;
        const auto common = fraction_ == 0 ? product : std::max(product, exponent_);
        // A product has at most 106 significant bits. Beyond 128
        // places only the sign of a nonzero addend can break a tie.
        const auto align = [&](double v, std::int64_t e) {
            if (v == 0) return v;
            return std::scalbn(v, static_cast<int>(std::max<std::int64_t>(-128, e - common)));
        };
        set(std::fma(-factor, align(x.fraction_, product), align(fraction_, exponent_)), common);
    }

    double divide(double pivot) noexcept {
        int power;
        const auto divisor = std::frexp(pivot, &power);
        const auto scale = exponent_ - power;
        // Split the scale between the operands, so the final division
        // itself rounds a subnormal output. Keep the extended result
        // for the remaining rows, including after output underflow.
        const int shift = static_cast<int>(std::clamp<std::int64_t>(scale, -1200, 1200));
        const auto value = std::scalbn(fraction_, shift / 2) / std::scalbn(divisor, shift / 2 - shift);
        set(fraction_ / divisor, scale);
        return value;
    }
};

// In-place substitution on a consecutive group of right-hand sides.
// Their first 'skip' components are known to vanish before the solve.
void substitute_block(const Matrix<double>& lu, double* x, std::size_t stride, std::size_t count,
                      std::size_t skip = 0) {
    const auto n = lu.rows();
    const auto update = update_kernel();
    DiagonalFn diagonal = nullptr;
#ifdef RADIX_HAS_AVX512
    if (update == update512 && count % 8 == 0) diagonal = diagonal512;
#endif
#ifdef RADIX_HAS_FMA
    if (update == update256 && count % 4 == 0) diagonal = diagonal256;
#endif
    auto apply_diagonal = [&](std::size_t i, std::size_t end, bool upper) {
        diagonal({end - i, count, x + i * stride, lu.data() + i * n + i, stride, n, upper});
    };
    // Outside a diagonal panel every dependency is available. Reuse
    // these rows of x for the whole panel in a rectangular update.
    const auto width = stride >= 4 ? std::size_t{16} : n;
    // Forward panels preserve the increasing k order even for a
    // single column. Keep backward substitution's original ordering.
    const auto forward = stride == 1 ? std::size_t{16} : width;
    for (std::size_t first = skip; first < n; first += forward) {
        const auto end = std::min(n, first + forward);
        if (first > skip)
            update({end - first, count, first - skip, x + first * stride, lu.data() + first * n + skip,
                    x + skip * stride, stride, n, stride});
        if (diagonal) {
            apply_diagonal(first, end, false);
            continue;
        }
        for (auto i = first + 1; i < end; ++i)
            update({1, count, i - first, x + i * stride, lu.data() + i * n + first, x + first * stride,
                    stride, n, stride});
    }
    for (std::size_t end = n; end;) {
        const auto first = end > width ? end - width : 0;
        if (end < n)
            update({end - first, count, n - end, x + first * stride, lu.data() + first * n + end,
                    x + end * stride, stride, n, stride});
        if (diagonal) {
            apply_diagonal(first, end, true);
            end = first;
            continue;
        }
        for (auto i = end; i-- > first;) {
            auto* const out = x + i * stride;
            if (i + 1 < end)
                update({1, count, end - i - 1, out, lu.data() + i * n + i + 1, x + (i + 1) * stride, stride,
                        n, stride});
            for (std::size_t j = 0; j < count; ++j) out[j] /= lu(i, i);
        }
        end = first;
    }
}

} // namespace

// Solve in pivot order, where P I P^T is diagonal. For a panel
// starting at column k all earlier rows in the forward solve are zero.
// Restore the original column order only when scattering the result.
Matrix<double> Substitution::inverse_panels() const {
    const auto n = lu.rows();
    auto x = memory::detail::MatrixAccess::output<double>(n, n);
    bool pivoted = false;
    for (std::size_t i = 0; i < n; ++i) pivoted |= permutation[i] != i;
    column_blocks(n, n, [&](std::size_t offset, std::size_t cols) {
        constexpr std::size_t width = 32;
        memory::Workspace scratch;
        auto* panel = scratch.get<double>(n * width).data();
        for (std::size_t first = offset; first < offset + cols; first += width) {
            const auto count = std::min(width, offset + cols - first);
            std::fill_n(panel, n * width, 0.);
            for (std::size_t j = 0; j < count; ++j) {
                const auto scale = row_shift(permutation[first + j]);
                panel[(first + j) * width + j] = scale ? std::scalbn(1., scale) : 1.;
            }
            substitute_block(lu, panel, width, count, first);
            for (std::size_t i = 0; i < n; ++i) {
                const auto* row = panel + i * width;
                auto* target = x.data() + i * n;
                if (!pivoted)
                    std::copy_n(row, count, target + first);
                else
                    for (std::size_t j = 0; j < count; ++j) target[permutation[first + j]] = row[j];
            }
        }
    });
    return x;
}

Matrix<double> Substitution::apply(MatrixView<double> rhs) const {
    const auto n = lu.rows(), cols = rhs.cols();
    auto x = memory::detail::MatrixAccess::output<double>(n, cols);
    if (!n || !cols) return x;
    column_blocks(n, cols, [&](std::size_t offset, std::size_t count) {
        std::vector<unsigned char> pending;
        for (std::size_t i = 0; i < n; ++i) {
            const auto row = permutation[i];
            const auto shift = row_shift(row);
            auto* const out = &x(i, offset);
            if (shift) {
                // Scaling a row must not overflow or discard bits of the RHS.
                // Recompute just the affected columns with an extended exponent.
                const auto limit =
                    shift > 0 ? std::scalbn(1., 1024 - shift) : std::numeric_limits<double>::infinity();
                for (std::size_t j = 0; j < count; ++j) {
                    const auto v = rhs(row, offset + j);
                    if (std::abs(v) < limit) {
                        out[j] = std::scalbn(v, shift);
                        if (shift > 0 || v == 0 || std::abs(out[j]) >= 0x1p-1022 ||
                            std::scalbn(out[j], -shift) == v)
                            continue;
                    }
                    out[j] = 0;
                    if (pending.empty()) pending.resize(count);
                    pending[j] = 1;
                }
            } else
                std::copy_n(rhs.row(row).data() + offset, count, out);
        }
        substitute_block(lu, x.data() + offset, cols, count);
        for (std::size_t j = 0; j < pending.size(); ++j) {
            if (pending[j] && !retry(rhs, x, offset + j))
                x(0, offset + j) = std::numeric_limits<double>::infinity();
        }
    });
    return x;
}

bool Substitution::retry(MatrixView<double> b, Matrix<double>& x, std::size_t col) const {
    const auto n = lu.rows();
    std::vector<ExtendedValue> values;
    values.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        const auto row = permutation[i];
        const auto rhs = b.cols() ? b(row, col) : double(row == col);
        if (!radix::detail::is_finite(rhs)) return false;
        values.emplace_back(rhs, row_shift(row));
        for (std::size_t k = 0; k < i; ++k) values[i].subtract_product(lu(i, k), values[k]);
    }
    for (std::size_t i = n; i-- > 0;) {
        for (std::size_t k = i + 1; k < n; ++k) values[i].subtract_product(lu(i, k), values[k]);
        const auto v = values[i].divide(lu(i, i));
        if (!radix::detail::is_finite(v)) return false;
        x(i, col) = v;
    }
    return true;
}

void Substitution::check(MatrixView<double> b, Matrix<double>& x, const char* message) const {
    for (std::size_t i = 0; i < x.span().size(); ++i)
        if (!radix::detail::is_finite(x.data()[i]) && !retry(b, x, i % x.cols())) throw LinAlgError(message);
}

} // namespace radix::linalg::detail
