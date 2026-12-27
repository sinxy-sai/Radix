#pragma once

#include "core/backend/compensated.hpp"
#include "core/backend/operations.hpp"
#include "elementary/kernels/exp_coefficients.hpp"

#include <algorithm>
#include <cmath>
#include <optional>

namespace radix::elementary::detail {

// The same positive series and range reductions run on a stack of
// floating-point words or on the expandable fixed-point grid. All
// differences below are known a priori to be nonnegative.
template<class Grid>
class Positive : public Grid {
    using I = typename Grid::Range;
    using Op = backend::Op;
    using Grid::argument;
    using Grid::product;
    using Grid::ratio;
    using Grid::done;
    const I one = argument(1.);

    // 2 atanh(t), 0 <= t <= 1/2. The tail including the first
    // omitted term is less than twice that term.
    I log_series(const I& t) const {
        const auto z = product(t,t);
        I power = t, sum = t;
        for (unsigned k = 3;; k += 2) {
            power = product(power, z);
            const auto term = power.divide(k);
            if (done(term, sum)) return I{sum.lo, (sum + term.times(2)).hi}.times(2);
            sum = sum + term;
        }
    }

    I ln2() const {
        if constexpr (Grid::fixed) return log_series(one.divide(3));
        else return this->log_two();
    }

    I ln10() const {
        if constexpr (Grid::fixed) return ln2().times(3) + log_series(one.divide(9));
        else return this->log_ten();
    }

    I log_magnitude(double x, bool shifted) const {
        if (shifted && std::abs(x) <= 0.5) {
            const auto d = argument(std::abs(x)), two = one.times(2);
            return log_series(ratio(d, x < 0 ? two-d : two+d));
        }
        if (!shifted && x >= 0.5 && x < 1.) {
            const auto a = argument(x);
            return log_series(ratio(one-a, one+a));
        }
        int k;
        I m;
        if (shifted) {
            const auto u = backend::math::sum(1., x);
            k = std::ilogb(u.hi);
            // If 1+x rounded up across a binade, use the lower binade.
            if (u.lo < 0 && u.hi == std::ldexp(1., k)) --k;
            const auto a = argument(std::abs(x));
            m = ratio(x < 0 ? one-a : one+a, argument(std::ldexp(1., k)));
        } else {
            const double f = std::frexp(x, &k);
            --k;
            m = argument(2*f);
        }
        const auto l = log_series(ratio(m-one, m+one));
        if (!k) return l;
        const auto offset = ln2().times(static_cast<unsigned>(std::abs(k)));
        return k < 0 ? offset-l : offset+l;
    }

public:
    using Grid::Grid;

    // exp(r)-1 for 0 <= r < 1.5. From the second term onward
    // successive terms decrease by at least a factor of two.
    I exp_series(const I& r) const {
        I term = r, sum = r;
        for (unsigned k = 2;; ++k) {
            term = product(term, r).divide(k);
            if (done(term, sum)) return {sum.lo, (sum + term.times(2)).hi};
            sum = sum + term;
        }
    }

    // The caller found a nonzero displacement from the unit circle.
    // Evaluate log(1+d)/2 without rounding either d or its logarithm.
    std::optional<double> log_near_unit(Op op, double x, double y) const {
        const auto a = argument(std::abs(x)), b = argument(std::abs(y));
        auto left = product(a, a) + product(b, b);
        auto right = one;
        if (op == Op::log1p) {
            right = x < 0. ? a.times(2) : argument(0.);
            if (x >= 0.) left = left + a.times(2);
        }
        const bool negative = left.hi < right.lo;
        if (!negative && !(right.hi < left.lo)) return {};
        const auto d = negative ? right - left : left - right;
        const auto two = one.times(2);
        auto l = log_series(ratio(d, negative ? two - d : two + d));
        if (op == Op::log2) l = ratio(l, ln2());
        if (op == Op::log10) l = ratio(l, ln10());
        return this->round(l, -1, negative);
    }

    // For severe cancellation, independently enclose exp(x)*cos(y) on
    // the growing fixed-point grid. The caller establishes cos(y) > 0.
    std::optional<double> evaluate_expm1_real(double x, double y) const {
        const auto c = this->circular(Op::cos, std::abs(y));
        if (!c || c->lo.negative()) return {};
        auto a = std::abs(x);
        unsigned k = 0;
        while (a > .5) {
            a *= .5;
            ++k;
        }
        auto e = one + exp_series(argument(a));
        for (unsigned i = 0; i < k; ++i) e = product(e, e);
        const auto p = x < 0 ? ratio(*c, e) : product(*c, e);
        if (p.hi < one.lo) return this->round(one-p, 0, true);
        if (p.lo > one.hi) return this->round(p-one, 0, false);
        return {};
    }

    template<Real T>
    std::optional<T> evaluate_hyperbolic(Op op, double x) const {
        if (op == Op::sinh || op == Op::cosh || op == Op::tanh) {
            unsigned k = 0;
            while (x > 0.5) {
                x *= 0.5;
                ++k;
            }
            auto e = one + exp_series(argument(x));
            for (unsigned i = 0; i < k; ++i) e = product(e, e);
            const auto inv = ratio(one, e);
            if (op == Op::tanh) return this->template rounded<T>(ratio(e-inv, e+inv));
            return this->template rounded<T>((op == Op::sinh ? e-inv : e+inv).divide(2));
        }

        const auto a = argument(x);
        I u;
        if (op == Op::atanh) {
            u = ratio(one+a, one-a);
        } else {
            const auto square = product(a, a);
            u = a + this->root(op == Op::asinh ? square+one : square-one);
        }
        // The logarithm argument can exceed the largest finite input.
        // Normalize on the integer grid without narrowing it to double.
        if (u.lo < one.lo) return {};
        const auto [base, k] = this->binade(u);
        if (u.hi > base.times(3).lo) return {};
        auto value = log_series(ratio(u-base, u+base));
        if (k) value = value + ln2().times(k);
        return this->template rounded<T>(op == Op::atanh ? value.divide(2) : value);
    }

    // Inputs have passed domain, trivial result and saturation checks.
    // For pow the base is positive and sign restoration is external.
    std::optional<double> evaluate_positive(Op op, double x, double y) const {
        if (op == Op::log || op == Op::log1p || op == Op::log2 || op == Op::log10) {
            const bool shifted = op == Op::log1p;
            auto v = log_magnitude(x, shifted);
            if (op == Op::log2) v = ratio(v, ln2());
            if (op == Op::log10) v = ratio(v, ln10());
            return this->round(v, 0, shifted ? x < 0 : x < 1);
        }

        const bool negative = op == Op::pow ? (x < 1) != (y < 0) : x < 0;
        auto a = op == Op::pow ? product(log_magnitude(x, false), argument(std::abs(y)))
                               : argument(std::abs(x));
        if (op == Op::exp2) a = product(a, ln2());
        // A rounded estimate only selects a candidate. Validate the range
        // using interval endpoints before applying the series tail bound.
        const double estimate = this->approximate(a);
        if (!(estimate < 750)) return {};
        const int k = std::max(0, static_cast<int>(estimate * backend::exp_constants::inv_ln2)-1);
        if (k) {
            const auto multiple = ln2().times(static_cast<unsigned>(k));
            if (a.lo < multiple.hi) return {};
            a = a - multiple;
        }
        if (!(a.hi < argument(1.5).lo)) return {};
        const auto delta = exp_series(a);
        const auto value = one + delta;
        if (op == Op::expm1) {
            // Keep the leading x when exp(x)-1 nearly cancels.
            const auto diff = k ? value - this->inverse_scale(k) : delta;
            return negative ? this->round(ratio(diff, value), 0, true)
                            : this->round(diff, k, false);
        }
        return negative ? this->round(ratio(one, value), -k, false)
                        : this->round(value, k, false);
    }
};

}  // namespace radix::elementary::detail
