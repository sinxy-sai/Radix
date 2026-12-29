#pragma once

#include "complex_polar.hpp"
#include "core/backend/operations.hpp"
#include "core/backend/compensated.hpp"

namespace radix::elementary::detail::inverse_complex {

using backend::Op;
namespace math = backend::math;
using math::Split;

template <Op K> inline constexpr bool swap_axes = K == Op::asinh || K == Op::atanh;
template <Op K> inline constexpr bool complementary = K == Op::acos || K == Op::acosh;
template <Op K> inline constexpr bool arctangent = K == Op::atan || K == Op::atanh;

// Keep squares, products of squares and the reciprocal of a squared
// distance normal, including the residuals of the portable products.
inline constexpr double minimum = 0x1p-160, maximum = 0x1p160;
inline constexpr double min_ordinate = 0x1p-12, outer_axis = 1. + 0x1p-26;

template <class V> struct Arguments {
    Split<V> ordinate, abscissa, increment;
};

template <class V> RADIX_KERNEL_INLINE Split<V> add(Split<V> a, Split<V> b) noexcept {
    const auto s = math::sum(a.hi, b.hi);
    return math::sum(s.hi, s.lo + (a.lo + b.lo));
}

template <class V> RADIX_KERNEL_INLINE Split<V> negate(Split<V> a) noexcept {
    return {V{0.} - a.hi, V{0.} - a.lo};
}

template <class Ops, class V> RADIX_KERNEL_INLINE Split<V> root(Split<V> a) noexcept {
    const V t = Ops::root(a.hi);
    return math::fast_sum(t, (Ops::difference(a.hi, t, t) + a.lo) * .5 / t);
}

template <class Ops, class V> RADIX_KERNEL_INLINE Split<V> circle_delta(V x, V y) noexcept {
    // (x-1)*(x+1) keeps the small distance to a branch point.
    const auto dx = math::raw_product<Ops>(math::sum(x, V{-1.}), math::sum(x, V{1.}));
    const auto yy = y * y;
    return add(dx, {yy, Ops::residual(y, y, yy)});
}

// Unnormalized distance with a first-order correction. Start the two
// square roots together while their residuals are still being computed.
template <class Ops, class V> RADIX_KERNEL_INLINE Split<V> distance(Split<V> dx, Split<V> yy) noexcept {
    const auto xx = math::raw_product<Ops>(dx, dx);
    const auto r = math::sum(yy.hi, xx.hi);
    const auto t = Ops::root(r.hi);
    const auto err = Ops::difference(r.hi, t, t) + (r.lo + (yy.lo + xx.lo));
    return {t, (.5 * err) / t};
}

template <Op K, class Ops, class V> RADIX_KERNEL_INLINE Arguments<V> reduce(V x, V y, V signed_x) noexcept {
    const Split<V> one{V{1.}, V{0.}};
    if constexpr (arctangent<K>) {
        // 2*Re atan(z) = atan2(2*x, 1-x*x-y*y).
        // 4*|Im atan(z)| = log1p(4*|y| / (x*x+(|y|-1)^2)).
        const auto dy = math::sum(y, V{-1.});
        const V xx = x * x;
        const auto yy = math::raw_product<Ops>(dy, dy);
        const auto z = math::sum(xx, yy.hi);
        const Split<V> d{z.hi, z.lo + (yy.lo + Ops::residual(x, x, xx))};
        const auto t = math::raw_quotient<Ops>(Split<V>{y * 4., V{0.}}, d);
        // x^2 + y^2 - 1 = d + 2*(y - 1). Retain both parts of
        // the displacement. With r = hypot(x, y+1), both d and |y-1|
        // are bounded by sqrt(d)*r, the length of the atan2 vector.
        const auto delta = add(d, {dy.hi + dy.hi, dy.lo + dy.lo});
        return {{x + x, V{0.}}, negate(delta), t};
    } else {
        if (Ops::regular(x, y)) {
            // cosh(v) is the mean distance to the two foci. Here its
            // distance from 1 is at least 2^-26, leaving over 75 bits
            // after subtraction. Multiply both angle arguments by sinh(v).
            const V square = y * y;
            const Split<V> yy{square, Ops::residual(y, y, square)};
            const auto r = distance<Ops>(math::sum(x, V{1.}), yy);
            const auto s = distance<Ops>(math::sum(x, V{-1.}), yy);
            const auto sum = add(r, s);
            const Split<V> a{sum.hi * .5, sum.lo * .5};
            const auto m = math::fast_sum(a.hi, V{-1.});
            const auto p = math::fast_sum(a.hi, V{1.});
            // The tail inherited from a can be nearly 2^-27 of a-1.
            // Normalize the product before sqrt: the quadratic term
            // omitted by the linear correction could otherwise move
            // the result across a binary64 rounding boundary.
            const auto z = math::multiply<Ops>(Split<V>{m.hi, m.lo + a.lo}, {p.hi, p.lo + a.lo});
            const auto t = Ops::root(z.hi);
            const Split<V> h{t, ((Ops::difference(z.hi, t, t) + z.lo) * .5) / t};
            const auto ay = math::raw_product<Ops>(a, {y, V{0.}});
            const auto xh = math::raw_product<Ops>(h, {complementary<K> ? signed_x : x, V{0.}});
            const auto v = math::fast_sum(h.hi, m.hi);
            const Split<V> inc{v.hi, (h.lo + m.lo) + (v.lo + a.lo)};
            if constexpr (complementary<K>)
                return {ay, xh, inc};
            else
                return {xh, ay, inc};
        }
        // Write asin(x+iy) = u+iv in the first quadrant. Then
        // sinh(v)^2 - cos(u)^2 = |z|^2 - 1 and sinh(v)*cos(u) = y.
        // Solve for the larger magnitude and divide for the smaller one.
        const auto t = circle_delta<Ops>(x, y);
        const auto inside = Ops::negative(t.hi);
        const auto abs_t = Ops::choose(inside, negate(t), t);
        const V four_yy = (y + y) * (y + y);
        const auto d =
            root<Ops>(add(math::raw_product<Ops>(t, t), {four_yy, Ops::residual(y + y, y + y, four_yy)}));
        const auto sum = add(abs_t, d);
        const auto large = root<Ops>(Split<V>{sum.hi * .5, sum.lo * .5});
        const auto small = math::quotient<Ops>(Split<V>{y, V{0.}}, large);
        const auto h = Ops::choose(inside, small, large);
        const auto c = Ops::choose(inside, large, small);
        const auto a = root<Ops>(add(one, math::raw_product<Ops>(h, h)));
        const auto b = math::multiply<Ops>(c, a);
        const auto inc = add(h, add(a, negate(one)));
        if constexpr (complementary<K>)
            return {b, {signed_x, V{0.}}, inc};
        else
            return {{x, V{0.}}, b, inc};
    }
}

template <Op K, class Ops, class V>
RADIX_KERNEL_INLINE std::pair<V, V> apply_signs(V x, V y, V angle, V log) noexcept {
    if constexpr (K == Op::acosh) return {log, Ops::with_sign(angle, y)};
    if constexpr (K == Op::acos) return {angle, V{-0.} - Ops::with_sign(log, y)};
    if constexpr (swap_axes<K>) return {Ops::with_sign(log, x), Ops::with_sign(angle, y)};
    return {Ops::with_sign(angle, x), Ops::with_sign(log, y)};
}

template <Op K, class Ops, bool Single, class V>
RADIX_KERNEL_INLINE std::pair<V, V> components(V x, V y, V angle, V log) noexcept {
    if constexpr (arctangent<K>) {
        angle = .5 * angle;
        log = .25 * log;
        // For x=1 and subnormal y/2 the leading correction -y^3/12
        // places exact half steps just below the binary32 midpoint.
        if constexpr (Single) log = Ops::narrow_tiny(log, swap_axes<K> ? y : x);
    }
    return apply_signs<K, Ops>(x, y, angle, log);
}

// Binary32 inputs and all their squared products fit in binary64. Keep
// the small root as a quotient and form cosh(v)-1 without subtraction.
// Endpoints which do not round together take the full two-word path.
inline constexpr double single_guard = 0x1p-39;

template <Op K, class Ops, class V> RADIX_KERNEL_INLINE std::pair<V, V> widened(V x, V y, V sx) noexcept {
    const V one{1.};
    V u, v, w;
    if constexpr (arctangent<K>) {
        const V dy = y - one;
        u = x + x;
        v = V{0.} - Ops::madd(dy, y + one, x * x);
        w = (4. * y) / Ops::madd(dy, dy, x * x);
    } else {
        const V t = Ops::madd(x - one, x + one, y * y);
        const V r = Ops::sqrt(Ops::madd(t, t, (y + y) * (y + y)));
        const V a = Ops::sqrt(.5 * (Ops::abs(t) + r));
        const V b = y / a;
        const auto inside = Ops::less(t, V{0.});
        const V h = Ops::choose(inside, b, a);
        const V c = Ops::choose(inside, a, b);
        const V ch = Ops::sqrt(Ops::madd(h, h, one));
        u = complementary<K> ? c * ch : x;
        v = complementary<K> ? sx : c * ch;
        w = h + (h * h) / (one + ch);
    }
    const V angle = widened_angle<Ops>(u, v);
    const V log = widened_log<Op::log1p, Ops>(w, one + w);
    if constexpr (arctangent<K>)
        return {.5 * angle, .25 * log};
    else
        return {angle, log};
}

#ifdef RADIX_HAS_FMA
template <Op K, ComplexScalar T> T fused(T z) noexcept;
template <Op K, ComplexScalar T> void batch(const T* x, T* out, std::size_t n) noexcept;
#endif
} // namespace radix::elementary::detail::inverse_complex
