#pragma once

#include "elementary/complex/operations.hpp"
#include "elementary/complex/scaling.hpp"
#include <numbers>
#include "exp_kernel.hpp"
#include "hyperbolic_grid.hpp"
#include "trig_kernel.hpp"
#include "core/backend/tables/circular_table.hpp"

namespace radix::elementary::detail::rotation {

namespace math = backend::math;
using backend::Op;
using math::Split;

template <class V> struct Parts {
    Split<V> sine, cosine;
};

template <class V> struct Scale {
    Split<V> first, second;
};

// A complex component needs the low words of BOTH factors. Rounding
// sin, cos and exp independently before the product loses this information.
template <class Ops, class V>
RADIX_KERNEL_INLINE Parts<V> circular(Split<V> a, V n, Split<V> s, Split<V> c) noexcept {
    // n*pi/512, |n| < 2^20. Retain the product tail for exp2.
    auto r = math::subtract_quadrants(a.hi, n * (1. / 256));
    r = math::fast_sum(r.hi, r.lo + a.lo);
    const V t = r.hi, z = t * t;
    const V ps = Ops::madd(z, Ops::madd(z, V{-1. / 5040}, V{1. / 120}), V{-1. / 6});
    const V pc = Ops::madd(z, Ops::madd(z, V{-1. / 720}, V{1. / 24}), V{-.5});
    const V ds = Ops::madd(t * z, ps, r.lo), dc = z * pc;
    const auto shift = [&](Split<V> x, Split<V> y) {
        const auto p = math::add_product<Ops>(x.hi, y.hi, t);
        const V tail = Ops::madd(y.lo, t, x.lo);
        const V rest = Ops::madd(x.hi, dc, p.lo) + Ops::madd(y.hi, ds, tail);
        return math::fast_sum(p.hi, rest);
    };
    return {shift(s, c), shift(c, {V{0.} - s.hi, V{0.} - s.lo})};
}

template <ComplexOp K, class Ops, class V> RADIX_KERNEL_INLINE Split<V> argument(V y) noexcept {
    if constexpr (K == ComplexOp::exp2) {
        const V h{std::numbers::ln2}, a = y * h;
        return {a, Ops::madd(y, V{ln2_tail}, Ops::residual(y, h, a))};
    } else
        return {y, V{0.}};
}

template <ComplexOp K, class Ops, class V>
RADIX_KERNEL_INLINE Scale<V> amplitude(V x, V n, V hi, V lo, V factor) noexcept {
    constexpr auto op = K == ComplexOp::exp2 ? Op::exp2 : Op::exp;
    const auto m = math::exp_kernel<op, Ops>(x, n, hi, lo, V{0.});
    return {{m.hi * factor, m.lo * factor}, {}};
}

inline constexpr double short_limit = 0x1p-7;

// Near zero, forming exp(x)*cos(y)-1 makes even easy inputs look
// uncertain. Keep expm1(x) and cos(y)-1 separate through the product.
template <class Ops, class V, class Check>
RADIX_KERNEL_INLINE void small_expm1(V x, V y, V abs_x, V* out, Check check) noexcept {
    const auto m = math::exp_reconstruct<Op::expm1, Ops>(Split<V>{x, 0.}, V{1.}, V{0.}, V{1.});
    const V z = y * y;
    const V ps = Ops::madd(z, Ops::madd(z, V{-1. / 5040}, V{1. / 120}), V{-1. / 6});
    const V pc = Ops::madd(z, Ops::madd(z, V{1. / 40320}, V{-1. / 720}), V{1. / 24});
    const auto s = math::fast_sum(y, (y * z) * ps);
    const auto c = math::fast_sum(z * (-.5), Ops::madd(z * z, pc, Ops::residual(y, y, z) * (-.5)));
    const auto mc = math::raw_product<Ops>(m, c);
    const auto ms = math::raw_product<Ops>(m, s);
    const auto r = math::sum(m.hi, c.hi), re = math::sum(r.hi, mc.hi);
    const auto im = math::fast_sum(s.hi, ms.hi);
    const auto store = [&](int i, V hi, V lo, V scale) {
        const V radius = scale * 0x1p-61;
        out[i] = hi + (lo - radius);
        check(out[i], hi + (lo + radius));
    };
    store(0, re.hi, (re.lo + r.lo) + (mc.lo + (m.lo + c.lo)), abs_x - c.hi);
    store(1, im.hi, im.lo + (ms.lo + s.lo), y);
}

// finish() rounds a component and records whether it needs refinement.
template <ComplexOp K, class V, class Finish>
RADIX_KERNEL_INLINE void combine(Parts<V> trig, Scale<V> scale, Finish finish, int sine_shift = 0,
                                 int sinh_shift = 0) noexcept {
    const auto [s, c] = trig;
    const auto [a, b] = scale;
    if constexpr (exponential_rotation<K>) {
        finish(0, c, a, 0);
        finish(1, s, a, sine_shift);
    } else if constexpr (K == ComplexOp::sinh) {
        finish(0, c, a, sinh_shift);
        finish(1, s, b, sine_shift);
    } else if constexpr (K == ComplexOp::cosh) {
        finish(0, c, b, 0);
        finish(1, s, a, sine_shift + sinh_shift);
    } else {
        if constexpr (K != ComplexOp::cos) {
            finish(0, s, b, sine_shift);
            finish(1, c, a, sinh_shift);
        }
        if constexpr (K != ComplexOp::sin) {
            constexpr auto offset = K == ComplexOp::sincos ? 2 : 0;
            finish(offset, c, b, 0);
            finish(offset + 1, Split<V>{V{0.} - s.hi, V{0.} - s.lo}, a, sine_shift + sinh_shift);
        }
    }
}

// tan(y+i*x) = (sin(y) cos(y) + i sinh(x) cosh(x)) / (cos(y)^2 + sinh(x)^2).
// tanh exchanges the roles of the axes. The sum of squares stays accurate
// at a pole, even when cos(2*y) + cosh(2*x) rounds to zero.
template <class Ops, class V>
RADIX_KERNEL_INLINE std::pair<Split<V>, Split<V>> tangent_parts(Parts<V> trig, Scale<V> scale,
                                                                bool tiny_scale = false) noexcept {
    const auto [s, c] = trig;
    const auto [h, k] = scale;
    auto d = math::raw_product<Ops>(c, c);
    if (!tiny_scale) {
        const auto hh = math::raw_product<Ops>(h, h);
        const auto t = math::sum(d.hi, hh.hi);
        d = {t.hi, t.lo + (d.lo + hh.lo)};
    }
    return {math::quotient<Ops>(math::raw_product<Ops>(s, c), d),
            math::quotient<Ops>(math::raw_product<Ops>(h, k), d)};
}

template <ComplexOp K>
inline constexpr double max_scale = tangent<K>             ? 40.
                                    : K == ComplexOp::exp2 ? 800.
                                                           : 560.;

template <ComplexOp K>
inline constexpr double exp_steps = K == ComplexOp::exp2 ? 32. : 32 * backend::exp_constants::inv_ln2;

template <ComplexOp K, class Ops, class V, class Check>
RADIX_KERNEL_INLINE void products(Parts<V> trig, Scale<V> scale, V* out, Check check) noexcept {
    if constexpr (tangent<K>) {
        const auto [circular, hyper] = tangent_parts<Ops>(trig, scale);
        const auto rounded = [&](int i, Split<V> p) {
            const V radius = p.hi * 0x1p-60;
            out[i] = p.hi + (p.lo - radius);
            check(out[i], p.hi + (p.lo + radius));
        };
        rounded(K == ComplexOp::tan ? 0 : 1, circular);
        rounded(K == ComplexOp::tan ? 1 : 0, hyper);
        return;
    }
    combine<K>(trig, scale, [&](int index, Split<V> a, Split<V> b, int) {
        auto p = math::raw_product<Ops>(a, b);
        // The product, not the possibly cancelled expm1 result, sets the scale.
        // In the circular grid |r| <= pi/1024. The rounded correction
        // starts with r^2/2 (< 2^-17). Allow for the table tails and
        // the exponential too. The coarser hyperbolic grid needs more room.
        const V radius = p.hi * (exponential_rotation<K> ? 0x1p-65 : 0x1p-61);
        if constexpr (K == ComplexOp::expm1) {
            if (index == 0) {
                const auto s = math::sum(p.hi, V{-1.});
                p = {s.hi, s.lo + p.lo};
            }
        }
        out[index] = p.hi + (p.lo - radius);
        check(out[index], p.hi + (p.lo + radius));
    });
}

} // namespace radix::elementary::detail::rotation
