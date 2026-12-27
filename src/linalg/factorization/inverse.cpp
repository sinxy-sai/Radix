#include "refinement.hpp"
#include "core/numeric/compensated.hpp"
#include "columns.hpp"
#include "kernels/update.hpp"
#include <radix/core/execution.hpp>
#include <radix/core/traits.hpp>
#include <radix/core/workspace.hpp>
#include <cstdint>
#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace radix::linalg::detail::refinement {
namespace {

// Both updates accumulate -XR. TwoSum locates the exact difference
// inside its rounding cell. Mark unresolved values for replacement.
inline double corrected(double value, double minus_step, double radius) noexcept {
    const auto result = numeric::sum(value, -minus_step);
    return radius < midpoint_gap(result.hi, result.lo) ? result.hi : std::numeric_limits<double>::quiet_NaN();
}

// Use one absolute error bound per right-hand side.
std::vector<unsigned char> inverse_step(const Matrix<double>& x, const Matrix<double>& r,
                                        VectorView<double> radius, Matrix<double>& change) {
    const auto n = x.rows();
    std::vector<unsigned char> pending(n);
    const auto update = update_kernel();
    column_blocks(n, n, [&](std::size_t offset, std::size_t cols) {
        if (n < 192) {
            update({n, cols, n, change.data() + offset, x.data(), r.data() + offset, n, n, n});
        } else {
            memory::Workspace scratch;
            constexpr auto panel_width = std::size_t{32};
            auto* packed = scratch.get<double>(n * panel_width).data();
            for (auto first = offset; first < offset + cols; first += panel_width) {
                const auto count = std::min(panel_width, offset + cols - first);
                for (std::size_t i = 0; i < n; ++i)
                    std::copy_n(r.data() + i * n + first, count, packed + i * panel_width);
                update({n, count, n, change.data() + first, x.data(), packed, n, n, panel_width});
            }
        }
        for (std::size_t i = 0; i < n; ++i) {
            const auto* start = x.data() + i * n;
            auto* row = change.data() + i * n;
            for (std::size_t j = offset; j < offset + cols; ++j) {
                row[j] = corrected(start[j], row[j], radius[j]);
                if (!radix::detail::is_finite(row[j])) pending[j] = 1;
            }
        }
    });
    return pending;
}

// For poorly scaled systems avoid coupling a small entry to the
// largest component of the entire inverse. Here each residual has a
// componentwise relative error below 2^-32 plus the underflow floor.
std::vector<unsigned char> weighted_step(const Matrix<double>& x, const Matrix<double>& r,
                                         VectorView<double> norms, double inverse, Matrix<double>& change) {
    const auto n = x.rows();
    const auto update = update_kernel();
    auto magnitudes = MatrixAccess::output<double>(n, n);
    for (std::size_t k = 0; k < n * n; ++k) magnitudes.data()[k] = -std::abs(r.data()[k]);
    const double tiny = inverse * 0x1p-960 + 0x1p-970;
    column_blocks(n, n, [&](std::size_t offset, std::size_t rows) {
        constexpr std::size_t panel = 16;
        memory::Workspace scratch;
        auto* input = scratch.get<double>(2 * panel * n).data();
        auto* bound = input + panel * n;
        for (auto first = offset; first < offset + rows; first += panel) {
            const auto count = std::min(panel, offset + rows - first);
            const auto* from = x.data() + first * n;
            auto* target = change.data() + first * n;
            for (std::size_t k = 0; k < count * n; ++k) input[k] = std::abs(from[k]);
            std::fill_n(bound, count * n, 0.);
            update({count, n, n, target, from, r.data(), n, n, n});
            update({count, n, n, bound, input, magnitudes.data(), n, n, n});
            std::fill_n(input, count * n, 0.);
            update({count, n, n, input, bound, magnitudes.data(), n, n, n});
            for (std::size_t row = 0; row < count; ++row) {
                const auto* scale = bound + row * n;
                double sum = 0;
                for (std::size_t j = 0; j < n; ++j) sum += input[row * n + j];
                // A^-1 = X + XD + XD^2 + XD^2 (I-D)^-1 D.
                // Bound the first two orders with |X||R| and |X||R|^2,
                // and the rest with the latter's row sum and ||D_j||.
                for (std::size_t j = 0; j < n; ++j) {
                    const auto index = row * n + j;
                    const auto radius = 0x1p-30 * scale[j] + 2 * input[index] + 4 * sum * norms[j] + tiny;
                    target[index] = corrected(from[index], target[index], radius);
                }
            }
        }
    });
    std::vector<unsigned char> pending(n);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j)
            if (!radix::detail::is_finite(change(i, j))) pending[j] = 1;
    return pending;
}

// Distinct first nonzeros form an upper triangle after permuting
// rows. Its inverse has the same zeros after permuting columns back.
// Last nonzeros give the lower triangular case. Dense matrices
// usually fail both tests after looking at two rows.
struct Triangle {
    bool upper;
    std::vector<std::size_t> pivots;

    void identify_zeros(Matrix<double>& change, std::vector<unsigned char>& pending) const {
        const auto n = pivots.size();
        for (std::size_t j = 0; j < n; ++j) {
            if (!pending[j]) continue;
            pending[j] = 0;
            for (std::size_t i = 0; i < n; ++i) {
                if (upper ? i > pivots[j] : i < pivots[j])
                    change(i, j) = 0;
                else if (!radix::detail::is_finite(change(i, j)))
                    pending[j] = 1;
            }
        }
    }
};

std::optional<Triangle> triangular_order(MatrixView<double> a) {
    const auto n = a.rows();
    std::vector<std::size_t> pivots(n);
    std::vector<unsigned char> seen(n);
    for (const bool upper : {true, false}) {
        std::fill(seen.begin(), seen.end(), std::uint8_t{});
        bool valid = true;
        for (std::size_t i = 0; i < n; ++i) {
            const auto row = a.row(i);
            std::size_t j = 0;
            while (j < n && row[upper ? j : n - 1 - j] == 0) ++j;
            if (j == n || seen[j]) {
                valid = false;
                break;
            }
            seen[j] = 1;
            pivots[i] = upper ? j : n - 1 - j;
        }
        if (valid) return Triangle{upper, std::move(pivots)};
    }
    return {};
}

} // namespace

// Certify components independently. The original refinement remains
// available for any column containing an unresolved component.
bool certify_inverse(MatrixView<double> a, MatrixView<double> rhs, Matrix<double>& x,
                     const Substitution& system) {
    const auto n = a.rows();
    if (n < 24 || n > 4096) return false;
    const auto [width, kernel] = layout(n);
    const double matrix = row_norm(a), inverse = row_norm(x.view());
    if (!(matrix > 0x1p-450 && matrix < 0x1p450 && inverse > 0x1p-450 && inverse < 0x1p450)) return false;
    const auto bias = 4 * matrix * inverse;
    constexpr std::size_t weighted_limit = 1024;
    const auto entries = a.storage();
    const bool sparse = static_cast<std::size_t>(std::count(entries.begin(), entries.end(), 0.)) >= n * n / 3;
    const auto triangle = sparse ? triangular_order(a) : std::nullopt;
    // For a banded input, tiny off-band inverse entries would force a
    // second residual on most columns after the absolute error test.
    const bool shifted =
        n >= 32 && kernel && bias >= 1 && bias <= 256 && (!sparse || triangle || n > weighted_limit);
    if (!shifted && n > weighted_limit) return false;
    std::optional<Residual> measured(std::in_place, n, n);
    auto& [r, norms, loss] = *measured;
    const Bounds b{matrix * (1 + 0x1p-24), 2 * inverse};
    Matrix<double> change(n, n);
    std::vector<unsigned char> pending;
    if (!shifted) {
        if (!residuals(a, rhs, x.view(), r, norms, loss.data())) return true;
        for (auto v : norms.span())
            if (!(v * n < .24)) {
                refine_columns(a, rhs, x, system, true, {}, std::move(measured));
                return true;
            }
        pending = weighted_step(x, r, norms.span(), inverse, change);
    } else {
        const auto groups = n / width;
        const Correction work{a, x.view(), rhs, r.data(), norms.data(), bias};
        execution::parallel_for(groups, n * n / (65536 / n), [&](std::size_t j) { kernel(work, j * width); });
        // Run the last, overlapping group after all other writes finish.
        if (n % width) kernel(work, n - width);

        // A shifted FMA leaves <= 1.3*u*B. Each recovered low word
        // is rounded once, then follows at most one panel of additions
        // and one addition per panel. Include the last additions and
        // an absolute term for underflow. Here 4*u^2 = 2^-104.
        constexpr auto block = residual_panel;
        const auto depth = std::min(n, block) + (n + block - 1) / block + 2;
        const double absolute = n * depth * 0x1p-104 * bias + 0x1p-1000;
        const auto error = [&](double norm) { return absolute + 0x1p-50 * norm; };
        double defect = 0;
        for (auto norm : norms.span()) {
            const auto bound = norm + error(norm);
            if (!(n * bound < .25)) return false;
            defect += bound;
        }
        // ||I-AX||_inf < 1/4 implies ||A^-1||_inf <= 4/3 ||X||_inf.
        // Let D = I - AX and R be its approximation in r. Then
        // A^-1 - (X + XR) = A^-1 ((D - R) + D R). Bound the two
        // terms by column, and charge the rounding of the product XR.
        const double growth = 2 * defect + n * 0x1p-51;
        for (auto& v : norms.span()) v = b.inverse * (error(v) + growth * v) + 0x1p-970;
        pending = inverse_step(x, r, norms.span(), change);
    }
    if (triangle) triangle->identify_zeros(change, pending);
    if (std::find(pending.begin(), pending.end(), 1) != pending.end()) {
        // Only an unshifted residual can be reused by the general solve.
        if (shifted) measured.reset();
        // Preserve the order of the original scalar tail and SIMD prefix.
        const auto indices = active_columns(n, [&](std::size_t j) { return pending[j] != 0; });
        if (indices.size() == n) {
            refine_columns(a, rhs, x, system, true, b, std::move(measured));
            for (std::size_t k = 0; k < x.span().size(); ++k)
                if (radix::detail::is_finite(change.data()[k])) x.data()[k] = change.data()[k];
            return true;
        }
        auto partial = gather(x.view(), indices);
        const auto sub_rhs = gather(rhs, indices);
        if (measured) measured->select(indices);
        refine_columns(a, sub_rhs.view(), partial, system, true, b, std::move(measured));
        for (std::size_t k = 0; k < indices.size(); ++k) {
            const auto j = indices[k];
            for (std::size_t i = 0; i < n; ++i)
                if (!radix::detail::is_finite(change(i, j))) change(i, j) = partial(i, k);
        }
    }
    x = std::move(change);
    return true;
}

} // namespace radix::linalg::detail::refinement
