#pragma once

#include "elementary/kernels/trig_kernel.hpp"
#include "elementary/kernels/series_cell.hpp"
#include "core/backend/operations.hpp"
#include <limits>

namespace radix::backend::math {

inline constexpr double float_acos_guard = 0x1p-41;
inline constexpr double float_acos_floor = 0x1p-52;
inline constexpr double float_angle_guard = 0x1p-41;

// In cell zero |t| <= 1/128 and the expansion is odd. The remaining
// atan cells satisfy |t| <= 1/256 and angle >= atan(1/128).
template <class Ops>
RADIX_KERNEL_INLINE double float_arc(double x, const tables::SeriesCell& cell, double base) noexcept {
    const double t = x - cell.center;
    const double z = t * t;
    const auto& c = cell.tail;
    const double p = Ops::madd(z, Ops::madd(t, c[3], c[2]), Ops::madd(t, c[1], c[0]));
    return Ops::madd(z, p, Ops::madd(t, cell.slope.hi, base));
}

template <Op K>
inline constexpr bool inverse_family = K == Op::asin || K == Op::acos || K == Op::atan || K == Op::atan2;

// In each half angle z is exact after widening from binary32. A small
// floor keeps high powers normal while the leading factor remains exact.
template <Op K, class Ops, class V> RADIX_KERNEL_INLINE unsigned float_inverse(V input, float* out) noexcept {
    static_assert(K == Op::asin || K == Op::acos);
    const auto valid = Ops::bounded(input, 1.);
    const V x = Ops::choose(valid, input, V{0.});
    const V a = Ops::abs(x);
    const auto small = Ops::bounded(a, .5);
    const V t = (V{1.} - a) * .5;
    const V z = Ops::choose(small, Ops::maximum(x * x, V{float_acos_floor}), t);
    const V tail = polynomial<Ops>(tables::asin_tail, z);
    const V lead = Ops::madd(z, Ops::madd(z, V{3. / 40}, V{1. / 6}), V{1.});
    const V p = Ops::madd(z * z * z, tail, lead);
    const V root = Ops::sqrt(t) * 2.;
    if constexpr (K == Op::asin) {
        const V scale = Ops::choose(small, a, V{0.} - root);
        const V base = Ops::choose(small, V{0.}, V{half_pi});
        return Ops::store(Ops::with_sign(Ops::madd(scale, p, base), x), float_acos_guard, valid, out);
    } else {
        const V scale = Ops::choose(small, V{0.} - x, Ops::with_sign(root, x));
        const V shift = Ops::choose(Ops::less(x, V{0.}), V{2. * half_pi}, V{0.});
        const V base = Ops::choose(small, V{half_pi}, shift);
        return Ops::store(Ops::madd(scale, p, base), float_acos_guard, valid, out);
    }
}

// Unsigned argument after reduction to 0 <= n <= d, d > 0.
// The same polynomial is used by the complex inverse functions.
template <bool Binary, class Ops, class V, class Mask>
RADIX_KERNEL_INLINE V float_argument(V n, V d, Mask swap, V x) noexcept {
    const auto shift = Ops::less(d * (constants::sqrt2<double> - 1.), n);
    const V r = Ops::choose(shift, n - d, n) / Ops::choose(shift, n + d, d);
    const V z = Ops::maximum(r * r, V{float_acos_floor});
    const V tail = polynomial<Ops>(tables::atan_tail, z);
    const V lead = Ops::madd(z, Ops::madd(z, V{1. / 5}, V{-1. / 3}), V{1.});
    const V p = Ops::madd(z * z * z, tail, lead);
    const V angle = Ops::madd(r, p, Ops::choose(shift, V{half_pi / 2}, V{0.}));
    V v = Ops::choose(swap, V{half_pi} - angle, angle);
    if constexpr (Binary) v = Ops::choose(Ops::less(x, V{0.}), V{2. * half_pi} - v, v);
    return v;
}

// Nonzero finite Cartesian components after widening.
template <class Ops, class V> RADIX_KERNEL_INLINE V float_phase(V x, V y) noexcept {
    const auto a = Ops::abs(x), b = Ops::abs(y);
    const V t = float_argument<true, Ops>(Ops::minimum(a, b), Ops::maximum(a, b), Ops::less(a, b), x);
    return Ops::with_sign(t, y);
}

// Rotate the first octant by pi/4 above tan(pi/8). The reduced ratio
// has magnitude <= sqrt(2)-1 up to rounding. Extreme finite ratios fit
// entirely in binary64 and a final binary32 interval protects tiny ties.
template <Op K, class Ops, class V>
RADIX_KERNEL_INLINE unsigned float_angle(V y, V other, float* out) noexcept {
    static_assert(K == Op::atan || K == Op::atan2);
    constexpr bool binary = K == Op::atan2;
    const V x = binary ? other : V{1.};
    const V a = Ops::abs(y), b = Ops::abs(x);
    const auto valid = binary ? Ops::both(Ops::positive(a), Ops::positive(b))
                              : Ops::bounded(a, std::numeric_limits<float>::max());
    const V n = Ops::choose(valid, Ops::minimum(a, b), V{0.});
    const V d = Ops::choose(valid, Ops::maximum(a, b), V{1.});
    const V v = float_argument<binary, Ops>(n, d, Ops::less(b, a), x);
    return Ops::store(Ops::with_sign(v, y), float_angle_guard, valid, out);
}

} // namespace radix::backend::math
