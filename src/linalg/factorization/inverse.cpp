#include "refinement.hpp"
#include "linalg/structure.hpp"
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

// Only reflect certified values, and only for exactly symmetric matrices.
bool symmetric(MatrixView<double> a) {
    for (std::size_t i = 0; i < a.rows(); ++i)
        for (std::size_t j = 0; j < i; ++j)
            if (a(i, j) != a(j, i)) return false;
    return true;
}

// Each job owns the upper entries in its columns and their transposes.
// The corresponding lower off-diagonal blocks are skipped by the update.
void reflect_columns(const Matrix<double>& x, const Matrix<double>& r, VectorView<double> radius,
                     Matrix<double>& change, UpdateFn update, std::size_t offset, std::size_t cols,
                     std::vector<unsigned char>& pending) {
    const auto n = x.rows();
    for (std::size_t j = offset; j < offset + cols; ++j) {
        for (std::size_t i = 0; i <= j; ++i) {
            auto value = corrected(x(i, j), change(i, j), radius[j]);
            if (!radix::detail::is_finite(value) && i < j) {
                // The transposed entry has an independent radius. Try
                // its full dot product before requesting another solve.
                double minus_step = 0;
                update({1, 1, n, &minus_step, x.data() + j * n, r.data() + i, 1, n, n});
                value = corrected(x(j, i), minus_step, radius[i]);
            }
            if (!radix::detail::is_finite(value)) pending[j] = 1;
            change(i, j) = value;
            if (i != j) change(j, i) = value;
        }
    }
}

// Use one absolute error bound per right-hand side.
std::vector<unsigned char> inverse_step(const Matrix<double>& x, const Matrix<double>& r,
                                        VectorView<double> radius, Matrix<double>& change, bool mirror) {
    const auto n = x.rows();
    std::vector<unsigned char> pending(n);
    const auto update = update_kernel();
    column_blocks(n, n, [&](std::size_t offset, std::size_t cols) {
        if (n < 192) {
            update({n, cols, n, change.data() + offset, x.data(), r.data() + offset, n, n, n});
        } else {
            memory::Workspace scratch;
            const auto panel_width = mirror ? std::size_t{16} : std::size_t{32};
            auto* packed = scratch.get<double>(n * panel_width).data();
            for (auto first = offset; first < offset + cols; first += panel_width) {
                const auto count = std::min(panel_width, offset + cols - first);
                for (std::size_t i = 0; i < n; ++i)
                    std::copy_n(r.data() + i * n + first, count, packed + i * panel_width);
                update({mirror ? first + count : n, count, n, change.data() + first, x.data(), packed, n, n,
                        panel_width});
            }
        }
        if (mirror) return reflect_columns(x, r, radius, change, update, offset, cols, pending);
        for (std::size_t i = 0; i < n; ++i) {
            const auto* start = x.data() + i * n;
            auto* row = change.data() + i * n;
            for (std::size_t j = offset; j < offset + cols; ++j) {
                row[j] = corrected(start[j], row[j], radius[j]);
                if (!radix::detail::is_finite(row[j])) pending[j] = 1;
            }
        }
    });
    // Propagate failures only once all column owners have finished.
    if (mirror) {
        for (std::size_t j = 0; j < n; ++j) {
            if (!pending[j]) continue;
            for (std::size_t i = 0; i < j; ++i)
                if (!radix::detail::is_finite(change(j, i))) pending[i] = 1;
        }
    }
    return pending;
}

std::vector<unsigned char> pending_columns(const Matrix<double>& change) {
    const auto n = change.rows();
    std::vector<unsigned char> pending(n);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j)
            if (!radix::detail::is_finite(change(i, j))) pending[j] = 1;
    return pending;
}

// A simultaneous permutation to block diagonal form preserves inverse
// zeros between distinct blocks. Check exact zeros in A even when the
// heuristic selecting the weighted path also counted small entries.
void clear_separate_blocks(MatrixView<double> a, Matrix<double>& change,
                           std::vector<unsigned char>& pending) {
    if (std::find(pending.begin(), pending.end(), 1) == pending.end()) return;
    const auto n = a.rows();
    const auto groups = small_components(a, n - 1);
    if (groups.size() < 2) return;
    std::vector<std::size_t> block(n);
    for (std::size_t k = 0; k < groups.size(); ++k)
        for (auto i : groups[k]) block[i] = k;
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j)
            if (block[i] != block[j]) change(i, j) = 0;
    pending = pending_columns(change);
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

// For poorly scaled systems avoid coupling a small entry to the
// largest component of the entire inverse. Here each residual has a
// componentwise relative error below 2^-32 plus the underflow floor.
static void weighted_step(MatrixView<double> a, const Matrix<double>& x, const Matrix<double>& r,
                          VectorView<double> norms, double inverse, Matrix<double>& change) {
    const auto n = x.rows();
    const auto update = update_kernel();
    auto magnitudes = MatrixAccess::output<double>(n, n);
    for (std::size_t k = 0; k < n * n; ++k) magnitudes.data()[k] = -std::abs(r.data()[k]);
    const double tiny = inverse * 0x1p-960 + 0x1p-970;
    column_blocks(n, n, [&](std::size_t offset, std::size_t rows) {
        constexpr std::size_t panel = 16;
        memory::Workspace scratch;
        auto* input = scratch.get<double>(3 * panel * n).data();
        auto* bound = input + panel * n;
        auto* next = bound + panel * n;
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
            // Allow for the correction, then keep the distance still
            // available before each entry reaches a rounding boundary.
            for (std::size_t k = 0; k < count * n; ++k) {
                const auto sum = numeric::sum(from[k], -target[k]);
                const auto gap = midpoint_gap(sum.hi, sum.lo);
                const auto mass = bound[k];
                bound[k] = gap * (1 - 0x1p-40) - (0x1p-30 * mass + 2 * input[k] + tiny);
                target[k] = sum.hi;
                if (bound[k] <= 0 && mass > tiny * 0x1p60 && input[k] < mass * 0x1p-16) {
                    const auto row = k / n, j = k % n;
                    double total = 0;
                    for (std::size_t col = 0; col < n; ++col) total += input[row * n + col];
                    const auto entry = refine_entry(a, x.view(), r.view(), first + row, j, mass, input[k],
                                                    4 * total * norms[j] + tiny);
                    if (radix::detail::is_finite(entry)) {
                        target[k] = entry;
                        bound[k] = std::numeric_limits<double>::infinity();
                    }
                }
            }
            // D = I - A X, ||D|| < 1/4. Bound X D^p (I-D)^-1 D by
            // 4 times the row sum of |X| |R|^p times ||R_j||. Extend
            // only while the tail can affect a rounding decision.
            for (unsigned power = 2;; ++power) {
                bool more = false;
                for (std::size_t row = 0; row < count; ++row) {
                    double sum = 0;
                    const auto base = row * n;
                    for (std::size_t j = 0; j < n; ++j) sum += input[base + j];
                    for (std::size_t j = 0; j < n; ++j) {
                        auto& gap = bound[base + j];
                        if (gap > 4 * sum * norms[j]) continue;
                        if (gap > 0 && power < 18)
                            more = true;
                        else
                            target[base + j] = std::numeric_limits<double>::quiet_NaN();
                    }
                }
                if (!more) break;
                std::fill_n(next, count * n, 0.);
                update({count, n, n, next, input, magnitudes.data(), n, n, n});
                for (std::size_t k = 0; k < count * n; ++k) bound[k] -= 2 * next[k];
                std::swap(next, input);
            }
        }
    });
}

// Certify components independently. The original refinement remains
// available for any column containing an unresolved component.
bool certify_inverse(MatrixView<double> a, MatrixView<double> rhs, Matrix<double>& x,
                     const Substitution& system) {
    const auto n = a.rows();
    if (n > 4096) return false;
    const auto [width, kernel] = layout(n);
    const double matrix = row_norm(a), inverse = row_norm(x.view());
    if (!(matrix > 0x1p-450 && matrix < 0x1p450 && inverse > 0x1p-450 && inverse < 0x1p450)) return false;
    const auto bias = 4 * matrix * inverse;
    constexpr std::size_t weighted_limit = 1024;
    const auto entries = a.storage();
    const bool sparse = static_cast<std::size_t>(std::count_if(entries.begin(), entries.end(), [&](double v) {
                            return std::abs(v) < matrix * 0x1p-36;
                        })) >= n * n / 3;
    const auto triangle = sparse ? triangular_order(a) : std::nullopt;
    // For a banded input, tiny off-band inverse entries would force a
    // second residual on most columns after the absolute error test.
    const bool shifted = kernel && bias >= 1 && bias <= 256 && (!sparse || triangle || n > weighted_limit);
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
        weighted_step(a, x, r, norms.span(), inverse, change);
        pending = pending_columns(change);
    } else {
        const Correction work{a, x.view(), rhs, r.data(), norms.data(), bias};
        const double absolute = shifted_residuals({width, kernel}, work);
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
        pending = inverse_step(x, r, norms.span(), change, n >= 192 && !sparse && symmetric(a));
    }
    if (triangle)
        triangle->identify_zeros(change, pending);
    else if (sparse)
        clear_separate_blocks(a, change, pending);
    if (shifted) measured.reset();
    finish_columns(a, rhs, x, system, true, b, std::move(change), pending, std::move(measured));
    return true;
}

} // namespace radix::linalg::detail::refinement
