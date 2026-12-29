#include "refinement.hpp"
#include "core/numeric/exact.hpp"
#include "core/numeric/compensated.hpp"
#include <radix/core/traits.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <vector>

namespace radix::linalg::detail::refinement {
namespace {
// An inverse row may satisfy the transposed system exactly. Its dot
// product can decide ties that no positive error radius can certify.
bool exact_row(MatrixView<double> a, MatrixView<double> w, std::size_t i) {
    const auto n = a.rows();
    for (auto v : w.row(i))
        if (!radix::detail::is_finite(v)) return false;
    for (std::size_t j = 0; j < n; ++j) {
        numeric::ExactSum<double> r;
        if (i == j) r.product(-1., 1.);
        for (std::size_t k = 0; k < n; ++k)
            if (w(i, k)) r.product(w(i, k), a(k, j));
        if (r.finite_sign() != 0) return false;
    }
    return true;
}

constexpr double unresolved = std::numeric_limits<double>::quiet_NaN();

class ExactRows {
    std::optional<Matrix<double>> inverse_;
    std::vector<int> status_;

public:
    double solve(MatrixView<double> a, MatrixView<double> rhs, const Substitution& system, std::size_t i,
                 std::size_t j) {
        if (!inverse_) {
            if (!system.can_form_identity()) return unresolved;
            inverse_.emplace(system.inverse_panels());
            status_.resize(a.rows());
        }
        if (!status_[i]) status_[i] = exact_row(a, inverse_->view(), i) ? 1 : -1;
        if (status_[i] < 0) return unresolved;
        numeric::ExactSum<double> sum;
        for (std::size_t k = 0; k < a.rows(); ++k) sum.product((*inverse_)(i, k), rhs(k, j));
        const auto value = sum.rounded();
        return radix::detail::is_finite(value) ? value : unresolved;
    }
};

using Sum = numeric::ExactSum<double>;
bool finite(double v) {
    return radix::detail::is_finite(v);
}

// Near-zero entries of a sparse exact solution cannot be resolved
// from a positive norm bound. Verify a candidate directly in that case.
bool exact_solution(MatrixView<double> a, MatrixView<double> rhs, VectorView<double> x, std::size_t col) {
    for (std::size_t k = 0; k < a.rows(); ++k)
        if (!finite(x[k])) return false;
    for (std::size_t i = 0; i < a.rows(); ++i) {
        Sum defect;
        defect.product(rhs(i, col), 1.);
        for (std::size_t k = 0; k < a.rows(); ++k)
            if (x[k]) defect.product(-a(i, k), x[k]);
        if (defect.finite_sign()) return false;
    }
    return true;
}

// Keep small corrections above the underflow range. For a final
// subnormal entry divide the exact numerator by the scale before
// rounding, avoiding double rounding across the normal boundary.
struct Magnification {
    double factor = 1.;
    Sum denominator;
    Magnification(MatrixView<double> x, std::size_t j) {
        bool tiny = false;
        for (std::size_t i = 0; i < x.rows(); ++i) {
            const auto v = std::abs(x(i, j));
            if (v > 0x1p800) return;
            tiny |= v < 0x1p-900;
        }
        if (tiny) { // RHS powers are applied to exact products below.
            factor = 0x1p128;
            denominator.product(factor, 1.);
        }
    }
    double round(const Sum& sum) const {
        const auto v = sum.rounded();
        if (factor == 1.) return v;
        if (std::abs(v) < 0x1p-893) return sum.divided_by(denominator);
        return v * 0x1p-128;
    }
};

double enclosed(const Sum& mid, double radius, const Magnification& scale) {
    Sum lower = mid, upper = mid;
    lower.product(-radius, 1.);
    upper.product(radius, 1.);
    const auto a = scale.round(lower);
    return finite(a) && a == scale.round(upper) ? a : unresolved;
}

} // namespace

// A single summand can account for nearly the entire correction XR.
// Recompute that defect exactly and retain two of its significands.
// Of XR^2 keep (XR)_ij R_jj. Its absolute majorant is first*|R_jj|,
// already part of second. The rest is still charged in full.
double refine_entry(MatrixView<double> a, MatrixView<double> x, MatrixView<double> r, std::size_t i,
                    std::size_t j, double first, double second, double tail) {
    const auto n = a.rows();
    std::size_t pivot = 0;
    double peak = 0;
    for (std::size_t k = 0; k < n; ++k) {
        const auto v = std::abs(x(i, k) * r(k, j));
        if (v > peak) {
            peak = v;
            pivot = k;
        }
    }
    if (!(peak >= .5 * first && std::abs(r(pivot, j)) >= 0x1p-800)) return unresolved;
    Sum defect, step;
    if (pivot == j) defect.product(1., 1.);
    double rest = 0;
    for (std::size_t k = 0; k < n; ++k) {
        defect.product(-a(pivot, k), x(k, j));
        if (k == pivot) continue;
        step.product(x(i, k), r(k, j));
        rest += std::abs(x(i, k) * r(k, j));
    }
    int exponent;
    double low;
    const auto high = defect.normalized(exponent, &low);
    if (exponent < -810 || exponent > 0) return unresolved;
    step.product(x(i, pivot), std::scalbn(high, exponent));
    step.product(x(i, pivot), std::scalbn(low, exponent));
    step.product(step.rounded(), r(j, j));
    step.product(x(i, j), 1.);
    const auto remaining = std::max(0., second - first * std::abs(r(j, j)));
    const auto radius = tail + 0x1p-30 * rest + 0x1p-96 * first + 0x1p-28 * second + 2 * remaining;
    if (!finite(radius)) return unresolved;
    Sum upper = step;
    step.product(-radius, 1.);
    upper.product(radius, 1.);
    const auto v = step.rounded();
    return finite(v) && v == upper.rounded() ? v : unresolved;
}

// The solution and its defect are accumulated separately in exact
// fixed point. Each additional solve uses the rounded defect as its
// right-hand side. No assumption about convergence is needed since
// only a correct rounding certificate can replace an entry.
Matrix<double> certified_step(MatrixView<double> a, MatrixView<double> rhs, MatrixView<double> y,
                              const Substitution& system, double inverse_norm, bool inverse,
                              VectorView<double> previous) {
    const auto n = a.rows(), cols = y.cols();
    Matrix<double> result(n, cols);
    ExactRows rows;
    Matrix<double> correction(n, 1), residual(n, 1);
    std::vector<Sum> values(n), defects(n);
    for (std::size_t j = 0; j < cols; ++j) {
        if (!previous[j]) {
            for (std::size_t i = 0; i < n; ++i) result(i, j) = y(i, j);
            continue;
        }
        const Magnification scale(y, j);
        for (std::size_t i = 0; i < n; ++i) {
            result(i, j) = unresolved;
            correction(i, 0) = y(i, j) * scale.factor;
            values[i] = {};
            defects[i] = {};
            defects[i].product(rhs(i, j), scale.factor);
        }
        double old = std::numeric_limits<double>::infinity();
        constexpr unsigned limit = 26;
        for (unsigned pass = 0; pass <= limit; ++pass) {
            if (!std::all_of(correction.span().begin(), correction.span().end(), finite)) break;
            double peak = 0;
            bool exact = true;
            for (std::size_t i = 0; i < n; ++i) {
                values[i].product(correction(i, 0), 1.);
                auto& d = defects[i];
                for (std::size_t k = 0; k < n; ++k)
                    if (a(i, k)) d.product(-a(i, k), correction(k, 0));
                const auto r = d.rounded();
                residual(i, 0) = r;
                peak = std::max(peak, std::abs(r));
                exact &= !r && d.finite_sign() == 0;
            }
            if (!(peak < old)) break;
            old = peak;
            const auto radius =
                exact ? 0. : std::max(0x1p-1073, inverse_norm * (peak * (1. + 0x1p-48) + 0x1p-1072));
            if (!finite(radius)) break;
            bool complete = true, maybe_sparse = false;
            for (std::size_t i = 0; i < n; ++i) {
                auto& v = result(i, j);
                if (finite(v)) continue;
                v = enclosed(values[i], radius, scale);
                if (finite(v)) continue;
                if (!inverse && pass == 2) v = rows.solve(a, rhs, system, i, j);
                if (finite(v)) continue;
                complete = false;
                maybe_sparse |= std::abs(values[i].rounded()) <= radius;
            }
            if (complete || pass == limit || !peak) break;
            if (maybe_sparse && (pass == 1 || pass == 3)) {
                // Reuse the consumed correction for the trial. A failed
                // zero test must preserve earlier exact row decisions.
                for (std::size_t i = 0; i < n; ++i) {
                    const auto v = result(i, j);
                    correction(i, 0) = finite(v)                                 ? v
                                       : std::abs(values[i].rounded()) <= radius ? 0.
                                                                                 : scale.round(values[i]);
                }
                if (exact_solution(a, rhs, correction.span(), j)) {
                    for (std::size_t i = 0; i < n; ++i) result(i, j) = correction(i, 0);
                    break;
                }
            }
            correction = system.apply(residual.view());
        }
    }
    return result;
}

} // namespace radix::linalg::detail::refinement
