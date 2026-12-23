#pragma once

#include <radix/elementary.hpp>
#include "backend/dispatch.hpp"
#include "backend/circular_table.hpp"
#include "backend/inverse_table.hpp"
#include "adaptive.hpp"
#include "backend/trig_kernel.hpp"
#include "reduction.hpp"
#include "refine.hpp"
#include "scalar_sign.hpp"
#include "sqrt_kernel.hpp"

#include <bit>
#include <cmath>
#include <cstdint>

namespace radix::elementary::detail {

namespace math = backend::math;
using Pair = math::Split<double>;
inline constexpr double pi = constants::pi<double>;
inline constexpr double half_pi = math::half_pi;
inline constexpr double nan_value = constants::quiet_nan<double>;
inline constexpr double inf = constants::infinity<double>;

// These limits are checked against the error budget in accuracy/bounds.py.
// The smaller adjacent spacing is unit * 2^-52, including at powers of two.
inline constexpr double small_limit = 0x1.ff4p-54;     // reserve 3/4096 spacing
inline constexpr double rotation_limit = 0x1.ff8p-54;  // reserve 1/2048
inline constexpr double tangent_limit = 0x1.ffp-54;    // reserve 1/1024

RADIX_KERNEL_INLINE bool within_limit(Pair v, double limit) noexcept {
    const auto previous = std::bit_cast<std::uint64_t>(std::abs(v.hi)) - 1;
    const auto exponent = previous & 0x7ff0000000000000ULL;
    const auto bound = exponent + std::bit_cast<std::uint64_t>(limit) - 0x3ff0000000000000ULL;
    return std::bit_cast<std::uint64_t>(std::abs(v.lo)) < bound;
}

struct ShortSeries { double c0, c1, c2, c3; };

template<backend::Op Kernel>
constexpr ShortSeries short_series() noexcept {
    using backend::Op;
    if constexpr (Kernel == Op::sin) return {-1. / 6, 1. / 120, -1. / 5040, 1. / 362880};
    if constexpr (Kernel == Op::cos) return {-0.5, 1. / 24, -1. / 720, 1. / 40320};
    if constexpr (Kernel == Op::tan) return {1. / 3, 2. / 15, 17. / 315, 62. / 2835};
    if constexpr (Kernel == Op::atan) return {-1. / 3, 1. / 5, -1. / 7, 1. / 9};
}

// 2^-27 <= |x| <= 2^-7. Rounding errors in the correction are
// suppressed by x^2 <= 2^-14, even without FMA.
template<backend::Op Kernel, class Ops>
RADIX_KERNEL_INLINE bool small_angle(double x, double& value) noexcept {
    constexpr bool cosine = Kernel == backend::Op::cos;
    constexpr auto c = short_series<Kernel>();
    const double z = x * x;
    const double p = cosine || Kernel == backend::Op::sin
        ? Ops::madd(z, Ops::madd(z, c.c2, c.c1), c.c0)
        : Ops::madd(z * z, Ops::madd(z, c.c3, c.c2), Ops::madd(z, c.c1, c.c0));
    const auto s = math::fast_sum(cosine ? 1. : x, (cosine ? z : x * z) * p);
    value = s.hi;
    return within_limit(s, small_limit);
}

// The second pass uses a split Taylor series. The high word must
// stay at least 2^-24 of the smaller spacing away from the midpoint.
inline constexpr double refined_limit = 0x1.fffffcp-54;

template<backend::Op Kernel, class Ops>
double circular_slow(double x) noexcept {
    using backend::Op;
    const double ax = std::abs(x);
    auto [q, r] = detail::reduce_angle(ax);
    if (ax > 1 && ax < 0x1p20 && std::abs(r.hi) < 0x1p-12 && std::abs(r.hi) >= 0x1p-27) {
        const auto reduced = fixed_point_reduce(ax);
        q = reduced.quadrant;
        r = reduced.remainder;
    }
    if (std::abs(r.hi) < 0x1p-150) return exact_trig(Kernel, x);
    const unsigned phase = (q + static_cast<unsigned>(Kernel == Op::cos)) & 3u;
    Pair v = refine<Ops>((phase & 1u) ? Series::cosine : Series::sine, r);
    if constexpr (Kernel == Op::tan)
        v = math::quotient<Ops>(v, refine<Ops>((phase & 1u) ? Series::sine : Series::cosine, r));
    if (!within_limit(v, refined_limit)) return exact_trig(Kernel, x);
    return toggle_sign(v.hi, Kernel == Op::cos ? 0. : x, Kernel == Op::tan ? phase & 1u : phase >> 1);
}

// sin(a+t) = S + C*t + S*(cos(t)-1) + C*(sin(t)-t). Keep the leading
// multiply-add residual separate from the small nonlinear correction.
template<class Ops>
RADIX_KERNEL_INLINE Pair rotate(Pair s, Pair c, double t, double ds, double dc) noexcept {
    const auto p = math::add_product<Ops>(s.hi, c.hi, t);
    const double lo = Ops::madd(c.lo, t, s.lo + p.lo);
    return math::fast_sum(p.hi, Ops::madd(s.hi, dc, Ops::madd(c.hi, ds, lo)));
}

// n has at most 20 bits. The leading product and first subtraction are
// exact. For |t| >= 2^-21, |n*b| < |t|/2 so first-t is also exact.
template<class Ops>
RADIX_KERNEL_INLINE Pair table_remainder(double x, double n) noexcept {
    if constexpr (Ops::fused) {
        constexpr double a = 0x1.921fb544p-8;
        constexpr double b = 0x1.0b4611a626331p-42;
        constexpr double c = 0x1.1701b839a2520p-96;
        const double first = x - n*a;
        const double t = Ops::madd(-n, b, first);
        const double lo = Ops::madd(-n, b, first-t);
        return {t, Ops::madd(-n, c, lo)};
    } else {
        return math::subtract_quadrants(x, n * 0x1p-8);
    }
}

template<backend::Op Kernel, class Ops>
RADIX_KERNEL_INLINE double table_result(double x, Pair r, std::uint64_t index) noexcept {
    using backend::Op;
    constexpr bool cosine = Kernel == Op::cos;
    constexpr bool tangent = Kernel == Op::tan;
    const auto phase = index + (cosine ? 256 : 0);
    const auto& a = backend::tables::rotations[phase & 511];
    const double t = r.hi, z = t * t;
    constexpr auto s = short_series<Op::sin>();
    constexpr auto c = short_series<Op::cos>();
    const double ds = Ops::madd(t * z, Ops::madd(z, Ops::madd(z, s.c2, s.c1), s.c0), r.lo);
    const double dc = z * Ops::madd(z, Ops::madd(z, c.c2, c.c1), c.c0);
    auto v = rotate<Ops>(a.sine, a.cosine, t, ds, dc);
    if constexpr (tangent) {
        const Pair negative{-a.sine.hi, -a.sine.lo};
        v = math::quotient<Ops>(v, rotate<Ops>(a.cosine, negative, t, ds, dc));
    }
    if (!within_limit(v, tangent ? tangent_limit : rotation_limit)) return circular_slow<Kernel, Ops>(x);
    return toggle_sign(v.hi, cosine ? 0. : x, tangent ? 0 : phase >> 9);
}

// Reuse the same small rotation after Cody-Waite or fixed-point
// reduction. Only a tiny remainder or an ambiguous result needs Taylor.
template<backend::Op Kernel, class Ops>
double large_angle(double x) noexcept {
    const auto [q, a] = reduce_angle(std::abs(x));
    const double encoded = a.hi * (256 * math::two_over_pi) + math::rounding_bias;
    const auto t = table_remainder<Ops>(a.hi, encoded - math::rounding_bias);
    if (std::abs(t.hi) < 0x1p-16) return circular_slow<Kernel, Ops>(x);
    const auto r = math::fast_sum(t.hi, t.lo + a.lo);
    const auto index = std::bit_cast<std::uint64_t>(encoded) + 256u*q;
    return table_result<Kernel, Ops>(x, r, index);
}

template<backend::Op Kernel, class Ops>
double circular(double x) noexcept {
    using backend::Op;
    constexpr bool cosine = Kernel == Op::cos;
    const double ax = std::abs(x);
    if (!(ax < 0x1p12)) return ax < inf ? large_angle<Kernel, Ops>(x) : nan_value;
    if (ax <= 0x1p-7) {
        if (ax < 0x1p-27) return cosine ? 1. : x;
        double quick;
        if (small_angle<Kernel, Ops>(x, quick)) return quick;
        return circular_slow<Kernel, Ops>(x);
    }

    // n <= 667544, so the existing three-part reduction also applies to
    // n/256. The half-turn table is shared by all three functions.
    const double encoded = ax * (256 * math::two_over_pi) + math::rounding_bias;
    const double n = encoded - math::rounding_bias;
    const auto r = table_remainder<Ops>(ax, n);
    if (std::abs(r.hi) < (Ops::fused ? 0x1p-21 : 0x1p-27)) return circular_slow<Kernel, Ops>(x);
    return table_result<Kernel, Ops>(x, r, std::bit_cast<std::uint64_t>(encoded));
}

// The index is taken from the high word, even on a cell boundary.
// In cell zero the center is zero to preserve relative accuracy.
template<bool Asin, class Ops, bool Shift = false>
RADIX_KERNEL_INLINE Pair inverse_cell(Pair x, double sign = 0.) noexcept {
    // Halve the cell width whenever the distance to 1 halves.
    const auto index = Asin
        ? (0x3ff0000000000000ULL - std::bit_cast<std::uint64_t>(1. - x.hi)) >> 46
        : static_cast<std::uint64_t>(static_cast<int>(x.hi * 128.));
    const auto& cell = (Asin ? backend::tables::asin_cells : backend::tables::atan_cells)[index];
    const double t = x.hi - cell.center;
    const double y = t + x.lo;
    const auto& base = Shift ? backend::tables::acos_values[2*index + (std::bit_cast<std::uint64_t>(sign)>>63)]
                             : cell.value;
    const auto p = math::add_product<Ops>(base.hi, cell.slope.hi, t);
    const double low = Ops::madd(cell.slope.lo, t, Ops::madd(cell.slope.hi, x.lo, base.lo));
    const double tail = math::polynomial<Ops>(cell.tail, y);
    return math::fast_sum(p.hi, Ops::madd(y * y, tail, low + p.lo));
}

inline constexpr double inverse_limit = 0x1.ffp-54;  // reserve 1/1024

template<class Ops, bool Acos>
double inverse(double x) noexcept {
    using backend::Op;
    const double ax = std::abs(x);
    if (!(ax <= 1)) return nan_value;
    if (ax == 1) return Acos ? (x < 0 ? pi : 0) : copy_sign(half_pi, x);
    if (ax < (Acos ? 0x1p-55 : 0x1p-27)) return Acos ? half_pi : x;
    const bool small = ax <= 0.9375;
    Pair r{ax, 0};
    if (!small) {
        const double t = (1 - ax) * 0.5;
        r = math::corrected_root<Ops>(t, scalar_sqrt(t));
    }
    const auto finish_half = [&](Pair a) {
        if constexpr (Acos) return x < 0 ? math::offset(2, Pair{-2*a.hi, -2*a.lo})
                                       : Pair{2*a.hi, 2*a.lo};
        else return math::offset(1, Pair{-2*a.hi, -2*a.lo});
    };
    if (small) {
        const auto a = inverse_cell<true, Ops, Acos>(r, x);
        if (within_limit(a, inverse_limit))
            return Acos ? toggle_sign(a.hi, x, 1) : copy_sign(a.hi, x);
    } else {
        const auto a = finish_half(inverse_cell<true, Ops>(r));
        if (within_limit(a, inverse_limit)) return Acos ? a.hi : copy_sign(a.hi, x);
    }
    // Re-establish |r| <= 1/2 before using the long series at zero.
    if (small && ax > 0.5) {
        const double t = (1 - ax) * 0.5;
        r = math::corrected_root<Ops>(t, scalar_sqrt(t));
    }
    const auto a = refine<Ops>(Series::arcsine, r);
    const auto v = ax > 0.5 ? finish_half(a)
        : (Acos ? math::offset(1, x < 0 ? a : Pair{-a.hi, -a.lo}) : a);
    if (!within_limit(v, refined_limit)) return exact_trig(Acos ? Op::acos : Op::asin, x);
    return Acos ? v.hi : copy_sign(v.hi, x);
}

template<class Ops, bool Binary>
double angle_refined(double y, double x, double n, double d, bool swap, bool negative) noexcept {
    const bool shift = n > 0.5 * d;
    double units = shift ? 0.5 : 0.;
    if (swap) units = 1. - units;
    if (negative) units = 2. - units;
    const Pair r = shift ? math::quotient<Ops>(math::fast_sum(-d, n), math::fast_sum(d, n))
                         : math::quotient<Ops>(Pair{n, 0}, Pair{d, 0});
    const Pair a = refine<Ops>(Series::arctangent, r);
    const auto v = math::offset(units, swap != negative ? Pair{-a.hi, -a.lo} : a);
    if (!within_limit(v, refined_limit))
        return exact_trig(Binary ? backend::Op::atan2 : backend::Op::atan, y, x);
    return copy_sign(v.hi, y);
}

template<class Ops>
double arctangent(double x) noexcept {
    const double a = std::abs(x);
    if (!(a >= 0x1p-27)) return x;
    if (a > 0x1p55) return copy_sign(half_pi, x);
    double quick;
    if (a <= 0x1p-7 && small_angle<backend::Op::atan, Ops>(x, quick)) return quick;
    const bool swap = a > 1;
    Pair r{a, 0};
    if (swap) {
        const double q = 1. / a;
        r = {q, Ops::difference(1., q, a) * q};
    }
    auto v = inverse_cell<false, Ops>(r);
    if (swap) v = math::offset(1, Pair{-v.hi, -v.lo});
    if (!within_limit(v, inverse_limit))
        return angle_refined<Ops, false>(x, 1., swap ? 1. : a, swap ? a : 1., swap, false);
    return copy_sign(v.hi, x);
}

template<class Ops>
double angle(double y, double x) noexcept {
    if (x != x || y != y) return nan_value;
    if (y == 0) return copy_sign(std::signbit(x) ? pi : 0.0, y);
    if (x == 0) return copy_sign(half_pi, y);
    const double ax = std::abs(x), ay = std::abs(y);
    if (ax == ay) return copy_sign(x < 0 ? 3 * (pi / 4) : pi / 4, y);
    const bool swap = ay > ax;
    double n = swap ? ax : ay, d = swap ? ay : ax;
    if (d == inf || n <= d * 0x1p-56) {
        if (swap) return copy_sign(half_pi, y);
        return copy_sign(x < 0 ? pi : tiny_ratio(n, d), y);
    }
    if (d > 0x1p500) { n *= 0x1p-600; d *= 0x1p-600; }
    if (d < 0x1p-500) { n *= 0x1p600; d *= 0x1p600; }
    const double w = 1. / d, q = n*w;
    const Pair r{q, Ops::difference(n, q, d)*w};
    const auto a = inverse_cell<false, Ops>(r);
    const bool negative = x < 0;
    const double units = swap ? 1. : static_cast<double>(std::bit_cast<std::uint64_t>(x) >> 63)*2.;
    const auto v = math::offset(units, Pair{toggle_sign(a.hi, x, swap), toggle_sign(a.lo, x, swap)});
    if (!within_limit(v, inverse_limit)) return angle_refined<Ops, true>(y, x, n, d, swap, negative);
    return copy_sign(v.hi, y);
}

}  // namespace radix::elementary::detail
