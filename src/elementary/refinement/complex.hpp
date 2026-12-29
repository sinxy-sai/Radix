#pragma once

#include "positive.hpp"
#include "elementary/complex/operations.hpp"
#include "arithmetic/dyadic.hpp"

namespace radix::elementary::detail {

// Absolute fixed-point bounds used when a binary64 component is exactly
// on a binary32 rounding boundary or both words of a result cancel.
template <class Grid> class ComplexGrid : public Positive<Grid> {
    using Base = Positive<Grid>;
    using I = typename Grid::Range;
    using Op = backend::Op;

protected:
    using Base::argument;
    using Base::log_series;
    using Base::one;
    using Base::product;
    using Base::ratio;

    // Normalize the squared radius before taking its logarithm.
    std::optional<I> magnitude(double x, double y, bool increment = false) const {
        // Scaling up is exact and avoids thousands of leading zero
        // bits before the first nonzero word of a tiny squared norm.
        int shift = 0;
        const double largest = std::max(std::abs(x), std::abs(y));
        if (!increment && largest < .5) {
            if (largest == 0.) return {};
            shift = std::ilogb(largest);
            x = std::ldexp(x, -shift);
            y = std::ldexp(y, -shift);
        }
        const auto a = argument(std::abs(x)), b = argument(std::abs(y));
        auto s = product(a, a) + product(b, b);
        if (increment) {
            s = s + one;
            s = x < 0. ? s - a.times(2) : s + a.times(2);
        }
        if (s.lo <= 0) return {};
        const auto bits = s.lo.bit_length() - 1;
        const auto unit = arithmetic::detail::power_of_two(bits);
        const I base{unit, unit};
        if (s.hi > unit * 3) return {};
        auto v = this->log_series(ratio(s - base, s + base));
        const int k = static_cast<int>(bits) - static_cast<int>(this->p) + 2 * shift;
        if (k) {
            const auto offset = this->ln2().times(std::abs(k));
            v = k > 0 ? v + offset : v - offset;
        }
        return I{v.lo / 2 - 1, v.hi / 2 + 1};
    }

public:
    using Base::Base;

    // 4 |Im atan(x+iy)| = 2 atanh(2y / (1+x^2+y^2)). Form the
    // denominator directly so a small y is never lost in 1-y.
    std::optional<double> atan_imag(double x, double y) const {
        const auto a = argument(x), b = argument(y);
        const auto t = ratio(b.times(2), one + product(a, a) + product(b, b));
        return this->round(log_series(t), -2, false);
    }

    // Recompute a single component when the product of two rounded
    // factors would cross a binary32 boundary. The sign is already known.
    std::optional<double> rotation(ComplexOp op, double x, double y, bool imag, bool negative) const {
        using enum ComplexOp;
        const bool exp_family = op == exp || op == exp2 || op == expm1;
        const bool quotient = op == tan || op == tanh;
        const bool sine = (op == sin) != imag;
        const bool hyper_sine = (op == sinh) != imag;
        auto phase = argument(std::abs(y));
        if (op == exp2) phase = product(phase, this->ln2());
        const auto trig = [&](Op func) -> std::optional<I> {
            if (!y) return func == Op::cos ? one : I{0, 0};
            return this->circular(func, phase);
        };

        double a = std::abs(x);
        unsigned k = 0;
        while (a > .5) {
            a *= .5;
            ++k;
        }
        auto scale = argument(a);
        if (op == exp2) scale = product(scale, this->ln2());
        auto e = one + this->exp_series(scale);
        for (unsigned i = 0; i < k; ++i) e = product(e, e);
        const auto absolute = [](const I& v) { return v.hi < 0 ? -v : v; };

        if (quotient) {
            const auto s = trig(Op::sin), c = trig(Op::cos);
            if (!s || !c) return {};
            const auto u = absolute(*s), v = absolute(*c);
            if (u.lo < 0 || v.lo <= 0) return {};
            const auto inv = ratio(one, e);
            const auto sh = (e - inv).divide(2), ch = (e + inv).divide(2);
            if (sh.lo < 0) return {};
            const auto den = product(v, v) + product(sh, sh);
            if (den.lo <= 0) return {};
            const auto num = (imag != (op == tanh)) ? product(sh, ch) : product(u, v);
            return this->round(ratio(num, den), 0, negative);
        }

        const auto t = trig(sine ? Op::sin : Op::cos);
        if (!t) return {};
        const auto v = absolute(*t);
        if (v.lo < 0) return {};
        I factor;
        if (exp_family)
            factor = x < 0 ? ratio(one, e) : e;
        else {
            const auto inv = ratio(one, e);
            factor = (hyper_sine ? e - inv : e + inv).divide(2);
        }
        if (factor.lo < 0) return {};
        auto result = product(v, factor);
        if (op == expm1 && !imag) result = t->hi < 0 ? result + one : absolute(result - one);
        return this->round(result, 0, negative);
    }

    std::optional<double> log_component(Op op, double x, double y, bool phase) const {
        const bool increment = op == Op::log1p;
        std::optional<I> value;
        if (phase)
            value = this->angle(y, x, increment);
        else
            value = magnitude(x, y, increment);
        if (!value || (value->lo <= 0 && value->hi >= 0)) return {};
        const bool negative = value->hi < 0;
        auto a = negative ? -*value : *value;
        if (op == Op::log2) a = ratio(a, this->ln2());
        if (op == Op::log10) a = ratio(a, this->ln10());
        return this->round(a, 0, negative);
    }
};

} // namespace radix::elementary::detail
