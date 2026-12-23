#pragma once

#include <radix/elementary.hpp>
#include "backend/dispatch.hpp"
#include "backend/circular_table.hpp"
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

// At a binade boundary use the smaller of the two adjacent spacings.
template<class Ops>
RADIX_KERNEL_INLINE bool ambiguous(Pair value, double reduced, double guard) noexcept {
    const auto previous = std::bit_cast<std::uint64_t>(std::abs(value.hi)) - 1;
    const auto unit = std::bit_cast<double>(previous & 0x7ff0000000000000ULL);
    return std::abs(value.lo) >= math::midpoint_limit<Ops>(unit, reduced, guard);
}

// These limits are checked against the error budget in accuracy/bounds.py.
// The smaller adjacent spacing is unit * 2^-52, including at powers of two.
inline constexpr double small_limit = 0x1.fep-54;      // reserve 1/512 spacing
inline constexpr double rotation_limit = 0x1.ff8p-54;  // reserve 1/2048
inline constexpr double tangent_limit = 0x1.ffp-54;    // reserve 1/1024

inline bool within_limit(Pair v, double limit) noexcept {
    const auto previous = std::bit_cast<std::uint64_t>(std::abs(v.hi)) - 1;
    const auto unit = std::bit_cast<double>(previous & 0x7ff0000000000000ULL);
    return std::abs(v.lo) < limit * unit;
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
    const double p = Ops::madd(z * z, Ops::madd(z, c.c3, c.c2), Ops::madd(z, c.c1, c.c0));
    const auto s = math::fast_sum(cosine ? 1. : x, (cosine ? z : x * z) * p);
    value = s.hi;
    return within_limit(s, small_limit);
}

// Keep the long reduction and double-word polynomials off the common
// path. Recompute from x, not from a rounded table remainder.
template<backend::Op Kernel, class Ops>
double circular_slow(double x) noexcept {
    using backend::Op;
    const auto [q, r] = detail::reduce_angle(std::abs(x));
    const unsigned phase = (q + static_cast<unsigned>(Kernel == Op::cos)) & 3u;
    const auto z = math::raw_product<Ops>(r, r);
    const auto series = [&](bool cosine) {
        if (std::abs(x) < 0x1p12)
            return refine<Ops>(cosine ? Series::cosine : Series::sine, r);
        return cosine ? math::cosine<Ops>(z) : math::sine<Ops>(r, z);
    };
    Pair v = series(phase & 1u);
    if constexpr (Kernel == Op::tan)
        v = math::quotient<Ops>(v, series(!(phase & 1u)));
    if (std::abs(x) >= 0x1p12 && ambiguous<Ops>(v, r.hi, math::circular_guard)) {
        v = refine<Ops>((phase & 1u) ? Series::cosine : Series::sine, r);
        if constexpr (Kernel == Op::tan)
            v = math::quotient<Ops>(v, refine<Ops>((phase & 1u) ? Series::sine : Series::cosine, r));
    }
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

template<backend::Op Kernel, class Ops>
double circular(double x) noexcept {
    using backend::Op;
    constexpr bool cosine = Kernel == Op::cos;
    constexpr bool tangent = Kernel == Op::tan;
    const double ax = std::abs(x);
    if (!(ax < 0x1p12)) return ax < inf ? circular_slow<Kernel, Ops>(x) : nan_value;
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
    const auto r = math::subtract_quadrants(ax, n * 0x1p-8);
    if (std::abs(r.hi) < 0x1p-27) return circular_slow<Kernel, Ops>(x);
    const auto phase = std::bit_cast<std::uint64_t>(encoded) + (cosine ? 256 : 0);
    const auto& a = backend::tables::rotations[phase & 511];
    const double t = r.hi, z = t * t;
    constexpr auto s = short_series<Op::sin>();
    constexpr auto c = short_series<Op::cos>();
    const double ds = Ops::madd(t * z, Ops::madd(z, Ops::madd(z, s.c2, s.c1), s.c0), r.lo);
    const double dc = z * Ops::madd(z, Ops::madd(z, Ops::madd(z, c.c3, c.c2), c.c1), c.c0);
    auto v = rotate<Ops>(a.sine, a.cosine, t, ds, dc);
    if constexpr (tangent) {
        const Pair negative{-a.sine.hi, -a.sine.lo};
        v = math::quotient<Ops>(v, rotate<Ops>(a.cosine, negative, t, ds, dc));
    }
    if (!within_limit(v, tangent ? tangent_limit : rotation_limit)) return circular_slow<Kernel, Ops>(x);
    return toggle_sign(v.hi, cosine ? 0. : x, tangent ? 0 : phase >> 9);
}

using math::offset;

// For 0 <= n <= d, reduce around pi/4 directly from n and d.
// Combine the quadrant and octant before adding one multiple of pi/2.
template<class Ops>
RADIX_KERNEL_INLINE double atan_unit(double n, double d, bool swap, bool negative) noexcept {
    if (d > 0x1p970) { n *= 0x1p-600; d *= 0x1p-600; }
    if (d < 0x1p-900) { n *= 0x1p600; d *= 0x1p600; }
    const bool shift = n > (constants::sqrt2<double> - 1) * d;
    double units = shift ? 0.5 : 0.;
    if (swap) units = 1. - units;
    if (negative) units = 2. - units;
    const auto finish = [&](Pair a) {
        return offset(units, swap != negative ? Pair{-a.hi, -a.lo} : a);
    };
    if (d == inf || n < 0x1p-54 * d) return finish({n / d, 0}).hi;
    const Pair x = shift ? math::quotient<Ops>(math::fast_sum(-d, n), math::fast_sum(d, n))
                         : (d == 1 ? Pair{n, 0} : math::quotient<Ops>(Pair{n, 0}, Pair{d, 0}));
    const auto v = finish(math::atan_small<Ops>(x));
    if (ambiguous<Ops>(v, x.hi, math::atan_guard))
        return finish(refine<Ops>(Series::arctangent, x)).hi;
    return v.hi;
}

template<class Ops>
double angle(double y, double x) noexcept {
    if (x != x || y != y) return nan_value;
    if (y == 0) return copy_sign(std::signbit(x) ? pi : 0.0, y);
    if (x == 0) return copy_sign(half_pi, y);
    const double ax = std::abs(x), ay = std::abs(y);
    if (ax == ay) return copy_sign(x < 0 ? 3 * (pi / 4) : pi / 4, y);  // Includes infinities.
    const double v = ay < ax ? atan_unit<Ops>(ay, ax, false, x < 0)
                             : atan_unit<Ops>(ax, ay, true, x < 0);
    return copy_sign(v, y);
}

template<class Ops, bool Acos>
double inverse(double x) noexcept {
    const double ax = std::abs(x);
    if (!(ax <= 1)) return nan_value;
    if (ax == 1) return Acos ? (x < 0 ? pi : 0) : copy_sign(half_pi, x);
    const bool small = ax <= 0.5;
    Pair r{ax, 0};
    if (!small) {
        // 1-|x| is exact here. Carry the root residual into the series.
        const double t = (1 - ax) * 0.5;
        r = math::corrected_root<Ops>(t, scalar_sqrt(t));
    }
    const auto finish = [&](Pair a) {
        if (small) {
            if constexpr (Acos) return offset(1, x < 0 ? a : Pair{-a.hi, -a.lo});
            else return a;
        }
        const Pair minus_twice{-2 * a.hi, -2 * a.lo};
        if constexpr (Acos) return x < 0 ? offset(2, minus_twice) : Pair{2 * a.hi, 2 * a.lo};
        else return offset(1, minus_twice);
    };
    auto v = finish(math::asin_small<Ops>(r));
    if (ambiguous<Ops>(v, r.hi, math::asin_guard)) v = finish(refine<Ops>(Series::arcsine, r));
    return Acos ? v.hi : copy_sign(v.hi, x);
}

template<class Ops>
double arctangent(double x) noexcept {
    const double a = std::abs(x);
    if (!(a >= 0x1p-27)) return x;  // Includes NaN and signed zero.
    double quick;
    if (a <= 0x1p-7 && small_angle<backend::Op::atan, Ops>(x, quick)) return quick;
    const double v = a <= 1 ? atan_unit<Ops>(a, 1, false, false)
                             : atan_unit<Ops>(1, a, true, false);
    return copy_sign(v, x);
}

}  // namespace radix::elementary::detail
