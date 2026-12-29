#pragma once

#include "complex.hpp"
#include "arithmetic/dyadic.hpp"

#include <limits>
#include <utility>

namespace radix::elementary::detail {

// Slow path for exp((a+ib) log(x+iy)). Work in absolute fixed-point
// units so cancellation in the phase, and not just at the final rounding
// step, is covered. All interval products below have nonnegative inputs.
template <class Grid> class PowerGrid final : public ComplexGrid<Grid> {
    using Base = ComplexGrid<Grid>;
    using I = typename Grid::Range;
    using Base::one;
    using Base::product;
    using Base::ratio;
    using Op = backend::Op;

    static I times(I t, double a) {
        const arithmetic::detail::Dyadic d(std::abs(a));
        if (!d.mantissa) return {0, 0};
        t = t.times(d.mantissa);
        if (d.exponent >= 0) {
            t = {t.lo << d.exponent, t.hi << d.exponent};
        } else {
            // Arithmetic right shifts give the lower endpoint directly.
            const auto bits = -d.exponent;
            t = {std::move(t.lo) >> bits, -((-t.hi) >> bits)};
        }
        return a < 0. ? -t : t;
    }

    struct Factor {
        I value;
        int shift;
    };

    std::optional<Factor> exponential(I t) const {
        if (t.lo <= 0 && t.hi >= 0) {
            if (t.hi - t.lo > one.lo / 2) return {};
            // |exp(x)-1| <= 2 |x| in this interval.
            return Factor{one + t.times(2), 0};
        }
        const bool negative = t.hi < 0;
        if (negative) t = -t;
        if (t.hi <= one.lo) {
            const auto e = one + this->exp_series(t);
            return Factor{negative ? ratio(one, e) : e, 0};
        }
        const auto l = this->ln2();
        const auto exponent = t.lo / l.hi;
        const auto saturation = one.lo.bit_length() + 1100;
        if (exponent > saturation) return Factor{one, negative ? -1100 : static_cast<int>(saturation)};
        const int k = static_cast<int>(arithmetic::detail::as_uint(exponent));
        const auto r = t - l.times(k);
        if (r.hi > one.lo) return {};
        const auto e = one + this->exp_series(r);
        return Factor{negative ? ratio(one, e) : e, negative ? -k : k};
    }

public:
    using Base::Base;

    std::optional<Complex<double>> evaluate(double x, double y, double a, double b) const {
        const auto l = this->magnitude(x, y);
        if (!l) return {};
        const auto angle = this->angle(std::abs(y), x);
        const auto t = std::signbit(y) ? -angle : angle;
        auto phase = times(t, a) + times(*l, b);
        if (phase.lo <= 0 && phase.hi >= 0) return {};
        const bool negative = phase.hi < 0;
        if (negative) phase = -phase;

        unsigned q = 0;
        if (phase.hi > one.lo / 2) {
            const auto half = this->half_pi();
            const auto n = (phase.lo + half.lo / 2) / half.lo;
            phase = phase - half.times(n);
            q = static_cast<unsigned>(arithmetic::detail::as_uint(n % 4));
        }
        if (phase.lo <= 0 && phase.hi >= 0) return {};
        const bool minus = phase.hi < 0;
        if (minus) phase = -phase;
        if (phase.hi > one.lo) return {};
        const auto scale = times(*l, a) - times(t, b);
        const bool swap = q & 1u;
        const bool cos_sign = (q == 1 || q == 2) != (minus && swap);
        const bool sin_sign = ((q >= 2) != (minus && !swap)) != negative;
        // The reduced phase lies in [2^-p,1]. Neither sine nor cosine
        // can be smaller than 2^(-p-1), so the scale alone can force
        // overflow of both magnitudes. Keep their quadrant signs.
        if (scale.hi < -one.times(800).lo || scale.lo > one.times(this->p + 1100).lo) {
            const double r = scale.hi < 0 ? 0. : std::numeric_limits<double>::infinity();
            return Complex<double>{cos_sign ? -r : r, sin_sign ? -r : r};
        }
        // Once both cancellations are resolved, the final series can
        // usually run on a small grid even for a 1000-bit exponent.
        if (this->p > 128) {
            const auto a0 = this->coarsen(scale, this->p - 128);
            const auto p0 = this->coarsen(phase, this->p - 128);
            if (auto v = PowerGrid(128, this->single).finish(a0, p0, swap, cos_sign, sin_sign)) return v;
        }
        return finish(scale, phase, swap, cos_sign, sin_sign);
    }

private:
    std::optional<Complex<double>> finish(const I& scale, const I& phase, bool swap, bool cos_sign,
                                          bool sin_sign) const {
        if (phase.lo <= 0 || phase.hi > one.lo) return {};
        auto s = this->series(Op::sin, phase);
        auto c = this->series(Op::cos, phase);
        if (s.lo <= 0 || c.lo <= 0) return {};

        const auto f = exponential(scale);
        if (!f) return {};
        if (swap) std::swap(s, c);
        const auto re = this->round(product(c, f->value), f->shift, cos_sign);
        const auto im = this->round(product(s, f->value), f->shift, sin_sign);
        if (!re || !im) return {};
        return Complex<double>{*re, *im};
    }
};
} // namespace radix::elementary::detail
