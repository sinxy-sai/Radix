#include "refinement.hpp"
#include "columns.hpp"
#include "kernels/update.hpp"
#include <radix/core/traits.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace radix::linalg::detail::refinement {

// Bound the norm of the inverse to tell if a correction is already enough to determine
// *each* rounded entry in one column. No assumption about the numerical
// accuracy of the LU factors is needed. We measure the defect of their
// correction with respect to the original, unscaled matrix.
std::optional<Bounds> bounds(MatrixView<double> a, MatrixView<double> x, VectorView<double> norms,
                             bool inverse, VectorView<std::size_t> permutation) {
    const auto n = a.rows();
    if (n > (1u << 20)) return {};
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
        for (std::size_t j = 0; j < n; ++j) {
            const auto i = permutation.empty() ? j : permutation[j];
            double row = 0;
            for (double v : a.row(i)) row += std::abs(v);
            b.matrix = std::max(b.matrix, up * row);
            const auto gap = 2 * std::abs(a(i, j)) - up * row;
            if (!(gap > 0)) return {};
            margin = std::min(margin, gap);
        }
        b.inverse = 2 / margin;
    }
    if (!(b.matrix > 0x1p-450 && b.matrix < 0x1p450 && b.inverse > 0x1p-450 && b.inverse < 0x1p450))
        return {};
    return b;
}

// FastTwoSum gives the exact location of x + w inside y's
// rounding interval. At powers of two use the shorter half.
double Column::add(double x, double w, double& error, double weight, double scale) noexcept {
    const double y = x + w;
    if (!radix::detail::is_finite(error) || !radix::detail::is_finite(y) || !radix::detail::is_finite(w)) {
        defect = std::numeric_limits<double>::infinity();
        error = gap = 0;
        return y;
    }
    const auto residual = std::abs(std::abs(w) <= std::abs(x) ? (x - y) + w : (w - y) + x);
    rounding = std::max(rounding, residual);
    defect = std::max(defect, std::abs(error));
    // The defect is consumed. Reuse its storage for this entry's gap.
    error = midpoint_gap(y, residual) * scale;
    gap = std::min(gap, error);
    correction = std::max(correction, std::abs(w) * weight);
    return y;
}

std::vector<Column> check_correction(MatrixView<double> a, MatrixView<double> x, Matrix<double>& correction,
                                     Matrix<double>& residual, VectorView<double> weights,
                                     VectorView<double> scales) {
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
                w = checks[j].add(x(i, j), w, residual(i, j), weights.empty() ? 1 : weights[i],
                                  scales.empty() ? 1 : scales[i]);
            }
        }
    });
    return checks;
}

namespace {

// When there are many right-hand sides, the cost of a trial inverse
// is shared across all the columns. Certify ||I-AW||_inf < 1/2 with
// an ordinary FMA product. The sole use of W is to bound ||A^-1||.
std::optional<Bounds> solve_bounds(MatrixView<double> a, MatrixView<double> x, const Substitution& system,
                                   Buffer<double>& scales) {
    if (auto b = bounds(a, x, {}, false, system.permutation)) return b;
    const auto n = a.rows();
    if (!system.can_form_identity()) return {};
    // A trial inverse is expensive for one short panel. A large
    // pivot spread may still justify the extra work. Only the verified
    // defect below, never this heuristic, supplies a bound.
    if (n > 32 && x.cols() < n / 3) {
        if (n > 128) return {};
        double low = std::numeric_limits<double>::infinity(), high = 0;
        for (std::size_t i = 0; i < n; ++i) {
            const auto pivot = std::abs(system.lu(i, i));
            low = std::min(low, pivot);
            high = std::max(high, pivot);
        }
        // A previous equilibration may have removed the spread.
        if (!system.shifts.empty() && low > high * 0x1p-5) return {};
    }
    const double matrix = (1 + 0x1p-24) * row_norm(a);
    if (!(matrix > 0x1p-450 && matrix < 0x1p450)) return {};
    auto w = system.inverse_panels();
    const auto trial = w.view();
    const auto inverse = row_norm(trial);
    if (!(inverse > 0x1p-450 && inverse < 0x1p450)) return {};
    // At most n FMAs per entry, and gamma(n) < n*2^-52.
    if (!(n * 0x1p-51 * (1 + matrix * inverse) < .125)) {
        // For widely varying column scales, use || |A| |W| || instead
        // of ||A|| ||W|| to bound the residual of the trial inverse.
        Buffer<double> rows(n);
        for (std::size_t i = 0; i < n; ++i)
            for (double v : trial.row(i)) rows[i] += std::abs(v);
        for (std::size_t i = 0; i < n; ++i) {
            double row = 1;
            for (std::size_t k = 0; k < n; ++k) row += std::abs(a(i, k)) * rows[k];
            if (!(n * 0x1p-51 * row < .125)) return {};
        }
    }
    Matrix<double> check(n, n);
    for (std::size_t i = 0; i < n; ++i) check(i, i) = 1.;
    const auto update = update_kernel();
    column_blocks(n, n, [&](std::size_t offset, std::size_t count) {
        update({n, count, n, check.data() + offset, a.storage().data(), w.data() + offset, n, a.row_stride(),
                n});
    });
    if (!(row_norm(check.view()) < .25)) return {};
    // With ||I-AW|| < 1/2 the 1-norm of row i of A^-1 is
    // bounded by twice that of row i of W. Enlarge rounding
    // gaps in those rows relative to the global inverse norm.
    if (matrix * inverse > 128) {
        scales = memory::detail::BufferAccess::output<double>(n);
        for (std::size_t i = 0; i < n; ++i) {
            double norm = 0;
            for (double v : trial.row(i)) norm += std::abs(v);
            scales[i] = inverse / std::max(norm, inverse * 0x1p-24);
        }
    }
    return Bounds{matrix, 2 * inverse};
}

// For a row-scaled system the variable scales can differ as well.
// Test strict diagonal dominance of A diag(v), with each binary
// power v_j taken from the pivot row. The error is now in x_j/v_j.
std::optional<Bounds> variable_bounds(MatrixView<double> a, const Substitution& system,
                                      Buffer<double>& weights) {
    const auto n = a.rows();
    weights = memory::detail::BufferAccess::output<double>(n);
    for (std::size_t j = 0; j < n; ++j) weights[j] = std::scalbn(1., system.shifts[system.permutation[j]]);
    double margin = std::numeric_limits<double>::max(), matrix = 0.;
    for (std::size_t j = 0; j < n; ++j) {
        const auto i = system.permutation[j];
        double s = 0;
        for (std::size_t k = 0; k < n; ++k) s += std::abs(a(i, k)) * weights[k];
        s = s * (1. + 0x1p-24) + 0x1p-980;
        const auto gap = 2 * std::abs(a(i, j)) * weights[j] - s;
        if (!(gap > 0x1p-40)) return {};
        margin = std::min(margin, gap);
        matrix = std::max(matrix, s);
    }
    for (auto& v : weights.span()) v = 1. / v;
    return Bounds{matrix, 2 / margin};
}
} // namespace

bool certify_solve(MatrixView<double> a, MatrixView<double> rhs, Matrix<double>& x,
                   const Substitution& system) {
    const auto n = a.rows(), cols = x.cols();
    if (n > 4096 || (n > 128 && cols < 4)) return false;
    const auto path = layout(cols);
    const auto solution = x.view();
    Buffer<double> scales, weights;
    if (system.graded && !path.kernel) return false;
    auto b = system.graded ? variable_bounds(a, system, weights) : solve_bounds(a, solution, system, scales);
    if (!b) return false;
    const Bounds original = *b;
    auto unshifted = [&] {
        if (system.graded) return false;
        refine_columns(a, rhs, x, system, false, original);
        return true;
    };
    if (!path.kernel) return unshifted();

    double peak = 0;
    if (!system.graded) {
        for (auto v : x.span()) peak = std::max(peak, std::abs(v));
    } else {
        for (std::size_t i = 0; i < n; ++i)
            for (auto v : solution.row(i)) peak = std::max(peak, std::abs(v) * weights[i]);
    }
    if (!(peak > 0x1p-450 && peak < 0x1p450)) return unshifted();
    if (!scales.empty()) {
        // Nonsymmetric scaling can make ||A||*||X|| much larger than
        // any dot product. Work in solution coordinates diag(v)^-1 X
        // for the bounds only. The two factors in A*X are unchanged.
        weights = memory::detail::BufferAccess::output<double>(n);
        for (std::size_t i = 0; i < n; ++i) {
            auto v = peak * 0x1p-32;
            for (double xij : solution.row(i)) v = std::max(v, std::abs(xij));
            weights[i] = std::scalbn(1., std::ilogb(v) + 1);
        }
        double magnitude = 0;
        for (std::size_t i = 0; i < n; ++i) {
            double row = 0;
            for (std::size_t k = 0; k < n; ++k) row += std::abs(a(i, k)) * weights[k];
            magnitude = std::max(magnitude, row);
        }
        for (auto& v : weights.span()) v = 1 / v;
        b->matrix = magnitude * (1 + 0x1p-24) + 0x1p-980;
        peak = 1;
    }
    const double bias = 4 * b->matrix * peak;
    if (!(bias > 0x1p-450 && bias < 0x1p450)) return unshifted();

    auto r = MatrixAccess::output<double>(n, cols);
    auto norms = memory::detail::BufferAccess::output<double>(cols);
    const Correction work{a, solution, rhs, r.data(), norms.data(), bias};
    const double loss = shifted_residuals(path, work);
    auto candidate = system.apply(r.view());
    auto checks = check_correction(a, solution, candidate, r, weights.span(),
                                   system.graded ? weights.span() : scales.span());
    // Reuse the residual storage. check_correction wrote each entry's
    // distance to the nearer rounding boundary into it.
    bool done = true;
    for (std::size_t j = 0; j < cols; ++j) {
        auto& c = checks[j];
        if (!weights.empty()) c.correction = std::max(c.correction, 0x1p-1020);
        norms[j] = c.radius(*b, norms[j], n, loss + norms[j] * 0x1p-50);
        done &= norms[j] < c.gap;
    }

    if (done) {
        x = std::move(candidate);
        return true;
    }
    if (system.graded) return false;
    std::vector<unsigned char> pending(cols);
    for (std::size_t j = 0; j < cols; ++j) {
        if (norms[j] < checks[j].gap) continue;
        pending[j] = 1;
        for (std::size_t i = 0; i < n; ++i)
            if (!(norms[j] < r(i, j))) candidate(i, j) = std::numeric_limits<double>::quiet_NaN();
    }
    finish_columns(a, rhs, x, system, false, original, std::move(candidate), pending);
    return true;
}

} // namespace radix::linalg::detail::refinement
