#pragma once

#include "backend/compensated.hpp"
#include "backend/operations.hpp"
#include "kernels/exp_coefficients.hpp"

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

    // 2 atanh(t), 0 <= t <= 1/3. The tail including the first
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

public:
    using Grid::Grid;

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
