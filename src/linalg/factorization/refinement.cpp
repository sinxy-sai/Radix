#include "refinement.hpp"
#include "columns.hpp"
#include "residual.hpp"
#include "kernels/update.hpp"
#include <radix/core/execution.hpp>
#include <radix/core/traits.hpp>
#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace radix::linalg::detail::refinement {

Layout layout([[maybe_unused]] std::size_t cols) {
#ifdef RADIX_HAS_AVX512
    if (cols >= 8 && backend::use_avx512()) return {8, correct512};
#endif
#ifdef RADIX_HAS_FMA
    if (cols >= 4 && backend::use_fma()) return {4, correct256};
#endif
    return {1, nullptr};
}

// The infinity norm is evaluated separately for each right-hand side.
// A difficult column must not prevent an improvement in another column.
bool residuals(MatrixView<double> a, MatrixView<double> rhs, MatrixView<double> x, Matrix<double>& r,
               Buffer<double>& norms, double* loss) {
    const auto n = a.rows(), cols = x.cols();
    const bool simd = backend::use_fma();
    const auto workers = n * n > 65536 ? cols : cols / (65536 / (n * n));
    const auto [width, kernel] = layout(cols);
    const auto groups = kernel ? cols / width : 0;
    // Every nonzero operand >= 2^-480 is a multiple of 2^-532,
    // so its product with another such operand is on the double grid.
    // Test this once, not for each dot product. Short RHS panels cannot
    // amortize a separate pass over the entire coefficient matrix.
    const auto on_grid = [](MatrixView<double> m) {
        for (const auto v : m.storage()) {
            constexpr auto threshold = std::bit_cast<std::uint64_t>(0x1p-480);
            if (radix::detail::magnitude_bits(v) - 1 < threshold - 1) return false;
        }
        return true;
    };
    const auto exact = groups && cols >= 16 && on_grid(a) && on_grid(x);
    const Correction work{a, x, rhs, r.data(), norms.data(), 0., loss, exact};
    execution::parallel_for(groups + cols - groups * width, workers, [&](std::size_t task) {
        if (task < groups) return kernel(work, task * width);
        const auto j = groups * width + (task - groups);
        Buffer<double> packed;
        VectorView<double> column = x.storage();
        if (cols != 1) {
            packed = memory::detail::BufferAccess::output<double>(n);
            for (std::size_t i = 0; i < n; ++i) packed[i] = x(i, j);
            column = packed.span();
        }
        double peak = 0, discarded = 0;
        for (std::size_t i = 0; i < n; ++i) {
            const auto v = residual<true>(rhs(i, j), a.row(i), column, simd, &discarded);
            r(i, j) = v;
            peak = radix::detail::is_finite(v) ? std::max(peak, std::abs(v))
                                               : std::numeric_limits<double>::infinity();
        }
        norms[j] = peak;
        if (loss) loss[j] = discarded;
    });
    return std::any_of(norms.begin(), norms.begin() + cols, [](double norm) { return norm > 0; });
}

double row_norm(MatrixView<double> a) {
    double peak = 0;
    for (std::size_t i = 0; i < a.rows(); ++i) {
        double s = 0;
        for (double x : a.row(i)) s += std::abs(x);
        peak = std::max(peak, s);
    }
    return peak;
}

Matrix<double> gather(MatrixView<double> a, VectorView<std::size_t> active) {
    auto r = MatrixAccess::output<double>(a.rows(), active.size());
    for (std::size_t i = 0; i < a.rows(); ++i)
        for (std::size_t k = 0; k < active.size(); ++k) r(i, k) = a(i, active[k]);
    return r;
}

namespace {
// Test whether the first correction is already enough to determine
// *each* rounded entry in one column. No assumption about the numerical
// accuracy of the LU factors is needed. We measure the defect of their
// correction with respect to the original, unscaled matrix.
std::optional<Bounds> bounds(MatrixView<double> a, MatrixView<double> x, VectorView<double> norms,
                             bool inverse) {
    const auto n = a.rows();
    if (n < 24 || n > (1u << 20)) return {};
    // gamma(n) < 2^-32. Leave slack for additions, products of
    // bounds and conversions. Decline unusually scaled inputs.
    constexpr double up = 1 + 0x1p-24;
    Bounds b;
    if (inverse) {
        // AX = I - R, so ||A^-1|| <= ||X|| / (1 - ||R||).
        const auto r = *std::max_element(norms.begin(), norms.end());
        if (!(r * n < .25)) return {};
        b.matrix = up * row_norm(a);
        b.inverse = 2 * row_norm(x);
    } else {
        // For any v, inspect its largest component in Av. Strict
        // diagonal dominance bounds the inverse without forming it.
        double margin = std::numeric_limits<double>::max();
        for (std::size_t i = 0; i < n; ++i) {
            double row = 0;
            for (double v : a.row(i)) row += std::abs(v);
            b.matrix = std::max(b.matrix, up * row);
            const auto gap = 2 * std::abs(a(i, i)) - up * row;
            if (!(gap > 0)) return {};
            margin = std::min(margin, gap);
        }
        b.inverse = 2 / margin;
    }
    if (!(b.matrix > 0x1p-450 && b.matrix < 0x1p450 && b.inverse > 0x1p-450 && b.inverse < 0x1p450))
        return {};
    return b;
}

struct Column {
    double correction{}, defect{}, rounding{};
    double gap = std::numeric_limits<double>::max();

    // FastTwoSum gives the exact location of x + w inside y's
    // rounding interval. At powers of two use the shorter half.
    double add(double x, double w, double& error) noexcept {
        const double y = x + w;
        if (!radix::detail::is_finite(error) || !radix::detail::is_finite(y) ||
            !radix::detail::is_finite(w)) {
            defect = std::numeric_limits<double>::infinity();
            error = gap = 0;
            return y;
        }
        const auto residual = std::abs(std::abs(w) <= std::abs(x) ? (x - y) + w : (w - y) + x);
        rounding = std::max(rounding, residual);
        defect = std::max(defect, std::abs(error));
        // The defect is consumed. Reuse its storage for this entry's gap.
        error = midpoint_gap(y, residual);
        gap = std::min(gap, error);
        correction = std::max(correction, std::abs(w));
        return y;
    }

    double radius(const Bounds& b, double norm, std::size_t n, double residual_error) const noexcept {
        if (!(norm > 0x1p-900 && norm < 0x1p900)) return std::numeric_limits<double>::infinity();
        // residual_error bounds the estimated b - Ax in infinity norm.
        // A length-n FMA update gives z = r - Aw
        // with absolute error <= gamma(n)(||r|| + ||A|| ||w||) plus
        // underflow. Thus ||b - A(x+w)|| is bounded by delta.
        const auto scale = norm + b.matrix * correction;
        const auto delta = defect + residual_error + scale * (n * 0x1p-51) + 0x1p-1000;
        return 2 * b.inverse * delta;
    }
};

std::vector<Column> check_correction(MatrixView<double> a, MatrixView<double> x, Matrix<double>& correction,
                                     Matrix<double>& residual) {
    const auto n = x.rows(), cols = x.cols();
    // This tests a small correction. The subtraction does not involve
    // the original, nearly equal right-hand side and Ax.
    const auto update = update_kernel();
    std::vector<Column> checks(cols);
    column_blocks(n, cols, [&](std::size_t offset, std::size_t count) {
        update({n, count, n, residual.data() + offset, a.storage().data(), correction.data() + offset, cols,
                a.row_stride(), cols});
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = offset; j < offset + count; ++j) {
                auto& w = correction(i, j);
                w = checks[j].add(x(i, j), w, residual(i, j));
            }
        }
    });
    return checks;
}

struct Selection {
    std::vector<std::size_t> active;
    std::vector<unsigned char> closer, certified;

    void select(MatrixView<double> a, Matrix<double>& x, Matrix<double>& correction, Matrix<double>& residual,
                Buffer<double>& norms, Bounds b, VectorView<double> loss) {
        const auto n = x.rows(), cols = x.cols();
        const auto checks = check_correction(a, x.view(), correction, residual);
        closer.resize(cols);
        for (std::size_t j = 0; j < cols; ++j) {
            const auto& check = checks[j];
            const double relative = norms[j] * 0x1p-32;
            const double absolute = loss[j] + 0x1p-51 * norms[j] + 0x1p-1000;
            const auto radius = check.radius(b, norms[j], n, std::min(relative, absolute));
            if (radius < check.gap) {
                for (std::size_t i = 0; i < n; ++i) x(i, j) = correction(i, j);
                norms[j] = 0;
                continue;
            }
            if (!radix::detail::is_finite(radius)) continue;
            // A smaller residual can correspond to a less accurate solution.
            // For an unresolved column compare the upper bound radius +
            // rounding to the old lower bound ||w|| - radius. Keep the
            // original conservative test and re-evaluate before accepting.
            const auto conservative = check.radius(b, norms[j], n, relative);
            closer[j] = conservative + check.rounding < check.correction / 16;
            // A single zero or tiny component must not block correct
            // rounding elsewhere. The first candidate already contains
            // these values. Only a second correction might replace them.
            for (std::size_t i = 0; i < n; ++i) {
                if (radius < residual(i, j)) {
                    if (certified.empty()) certified.resize(x.span().size());
                    certified[i * cols + j] = 1;
                    x(i, j) = correction(i, j);
                }
            }
        }
        active = active_columns(cols, [&](std::size_t j) { return norms[j] != 0; });
        for (std::size_t k = 0; k < active.size(); ++k) norms[k] = norms[active[k]];
    }
};

} // namespace

void refine_columns(MatrixView<double> a, MatrixView<double> rhs, Matrix<double>& x,
                    const Substitution& system, bool inverse, std::optional<Bounds> verified,
                    std::optional<Residual> initial) {
    const auto n = a.rows(), cols = x.cols();
    if (!initial) {
        initial.emplace(n, cols);
        if (!residuals(a, rhs, x.view(), initial->values, initial->norms, initial->loss.data())) return;
    }
    auto& [r, norms, next] = *initial;
    auto candidate = system.apply(r.view());
    Selection selection;
    const auto& active = selection.active;
    Matrix<double> selected_rhs(0, 0);
    if (const auto b = verified ? verified : bounds(a, x.view(), norms.span(), inverse)) {
        selection.select(a, x, candidate, r, norms, *b, next.span());
        if (active.empty()) return;
        if (active.size() < cols) {
            candidate = gather(candidate.view(), active);
            selected_rhs = gather(rhs, active);
            rhs = selected_rhs.view();
            r = MatrixAccess::output<double>(n, active.size());
        }
    } else {
        bool changed = false;
        for (std::size_t k = 0; k < x.span().size(); ++k) {
            auto& value = candidate.data()[k];
            value += x.data()[k];
            changed |= value != x.data()[k];
        }
        if (!changed) return;
    }
    const auto count = candidate.cols();
    auto target = [&](std::size_t j) { return count == cols ? j : active[j]; };
    for (unsigned pass = 0; pass < 2; ++pass) {
        residuals(a, rhs, candidate.view(), r, next);
        bool improved = false;
        for (std::size_t j = 0; j < count; ++j) {
            if (next[j] < norms[j] * (1 - 0x1p-31)) {
                const auto col = target(j);
                for (std::size_t i = 0; i < n; ++i)
                    if (!pass || selection.certified.empty() || !selection.certified[i * cols + col])
                        x(i, col) = candidate(i, j);
                norms[j] = next[j];
                improved |= next[j] != 0;
            } else if (!pass) {
                if (!selection.closer.empty() && selection.closer[target(j)] &&
                    radix::detail::is_finite(next[j])) {
                    for (std::size_t i = 0; i < n; ++i) x(i, target(j)) = candidate(i, j);
                }
                for (std::size_t i = 0; i < n; ++i) r(i, j) = 0;
            }
        }
        if (pass || !improved) return;
        candidate = system.apply(r.view());
        bool changed = false;
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = 0; j < count; ++j) {
                const auto current = x(i, target(j));
                candidate(i, j) += current;
                changed |= candidate(i, j) != current;
            }
        }
        if (!changed) return;
    }
}

} // namespace radix::linalg::detail::refinement

namespace radix::linalg::detail {

void refine(MatrixView<double> a, MatrixView<double> rhs, Matrix<double>& x, const Substitution& system,
            bool inverse) {
    if (a.rows() <= 1 || !x.cols()) return;
    if (inverse && refinement::certify_inverse(a, rhs, x, system)) return;
    refinement::refine_columns(a, rhs, x, system, inverse);
}

} // namespace radix::linalg::detail
