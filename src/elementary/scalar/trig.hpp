#pragma once

#include <radix/elementary.hpp>
#include "core/backend/operations.hpp"
#include "core/backend/tables/circular_table.hpp"
#include "elementary/tables/inverse_table.hpp"
#include "elementary/refinement/adaptive.hpp"
#include "elementary/refinement/angle_window.hpp"
#include "elementary/refinement/origin.hpp"
#include "elementary/kernels/trig_kernel.hpp"
#include "elementary/kernels/rounding.hpp"
#include "elementary/refinement/reduction.hpp"
#include "elementary/refinement/refine.hpp"
#include "sign.hpp"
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

using math::within_limit;
using math::refined_limit;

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

template<backend::Op Kernel, class Ops>
RADIX_COLD double circular_slow(double x) noexcept {
    using backend::Op;
    const double ax = std::abs(x);
    double quick;
    if (origin::refine<Kernel, Ops>(x, quick)) return quick;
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
RADIX_KERNEL_INLINE Pair rotation_parts(Pair s, Pair c, double t, double ds, double dc) noexcept {
    const auto p = math::add_product<Ops>(s.hi, c.hi, t);
    const double lo = Ops::madd(c.lo, t, s.lo);
    const double correction = Ops::madd(s.hi, dc, p.lo) + Ops::madd(c.hi, ds, lo);
    return {p.hi, correction};
}

// The fused difference is exact: a is a multiple of 2^-57 and the
// residue fits in 53 bits on even the finest nonzero cell grid (2^-61).
template<class Ops>
RADIX_KERNEL_INLINE Pair table_remainder(double x, double n) noexcept {
    if constexpr (Ops::fused) {
        constexpr double a = 0x1.921fb54442d18p-8;
        constexpr double b = 0x1.1a62633145c07p-62;
        const double first = Ops::madd(-n, a, x);
        const double t = Ops::madd(-n, b, first);
        return {t, Ops::madd(-n, b, first-t)};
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
    const auto parts = rotation_parts<Ops>(a.sine, a.cosine, t, ds, dc);
    if constexpr (Ops::fused && !tangent) {
        // |sin| and |cos| are at most one. Twice the largest absolute
        // margin reserved by rotation_limit also covers rounding the
        // endpoints. Keep the relative test for values near zero.
        constexpr double margin = 0x1p-62;
        const double lower = parts.hi + (parts.lo - margin);
        const double upper = parts.hi + (parts.lo + margin);
        if (lower == upper) return toggle_sign(lower, cosine ? 0. : x, phase >> 9);
    }
    auto v = math::fast_sum(parts.hi, parts.lo);
    if constexpr (tangent) {
        const Pair negative{-a.sine.hi, -a.sine.lo};
        const auto den = rotation_parts<Ops>(a.cosine, negative, t, ds, dc);
        v = math::quotient<Ops>(v, math::fast_sum(den.hi, den.lo));
    }
    if (!within_limit(v, tangent ? tangent_limit : rotation_limit)) return circular_slow<Kernel, Ops>(x);
    return toggle_sign(v.hi, cosine ? 0. : x, tangent ? 0 : phase >> 9);
}

// Reuse the same small rotation after Cody-Waite or fixed-point
// reduction. Only a tiny remainder or an ambiguous result needs Taylor.
template<backend::Op Kernel, class Ops>
double large_angle(double x) noexcept {
    if (std::abs(x) >= 0x1p20) {
        const auto [index, f] = table_fraction(std::abs(x));
        const auto r = math::multiply<Ops>(f, {half_pi / 256, math::half_pi_low / 256});
        if (std::abs(r.hi) < 0x1p-27) return circular_slow<Kernel, Ops>(x);
        return table_result<Kernel, Ops>(x, r, index);
    }
    const auto [q, a] = reduce_angle(std::abs(x));
    const double encoded = a.hi * (256 * math::two_over_pi) + math::rounding_bias;
    const auto t = table_remainder<Ops>(a.hi, encoded - math::rounding_bias);
    if (std::abs(t.hi) < 0x1p-16) return circular_slow<Kernel, Ops>(x);
    const auto r = math::fast_sum(t.hi, t.lo + a.lo);
    const auto index = std::bit_cast<std::uint64_t>(encoded) + 256u*q;
    return table_result<Kernel, Ops>(x, r, index);
}

template<backend::Op Kernel, class Ops>
RADIX_KERNEL_INLINE double short_origin(double x) noexcept {
    if (std::abs(x) < origin::direct_limit<Kernel>) return origin::direct<Kernel>(x);
    double quick;
    if (small_angle<Kernel, Ops>(x, quick)) return quick;
    return circular_slow<Kernel, Ops>(x);
}

template<backend::Op Kernel, class Ops>
double circular(double x) noexcept {
    const double ax = std::abs(x);
    if (!(ax < (Ops::fused ? 0x1p20 : 0x1p12)))
        return ax < inf ? large_angle<Kernel, Ops>(x) : nan_value;
    if (ax <= 0x1p-7) return short_origin<Kernel, Ops>(x);

    // Without FMA keep n <= 667544 for exact split products.
    const double encoded = ax * (256 * math::two_over_pi) + math::rounding_bias;
    const double n = encoded - math::rounding_bias;
    const auto r = table_remainder<Ops>(ax, n);
    if (std::abs(r.hi) < 0x1p-18 && (ax >= 0x1p12 || std::abs(r.hi) < 0x1p-27))
        return circular_slow<Kernel, Ops>(x);
    return table_result<Kernel, Ops>(x, r, std::bit_cast<std::uint64_t>(encoded));
}

// The index is taken from the high word, even on a cell boundary.
// In cell zero the center is zero to preserve relative accuracy.
template<bool Asin, class Ops, bool Shift = false>
RADIX_KERNEL_INLINE Pair raw_inverse_cell(Pair x, std::uint64_t phase = 0) noexcept {
    // Halve the cell width whenever the distance to 1 halves.
    const auto index = Asin
        ? (0x3ff0000000000000ULL - std::bit_cast<std::uint64_t>(1. - x.hi)) >> 46
        : static_cast<std::uint64_t>(static_cast<int>(x.hi * 128.));
    const auto& cell = (Asin ? backend::tables::asin_cells : backend::tables::atan_cells)[index];
    const double t = x.hi - cell.center;
    const double y = t + x.lo;
    const auto& base = !Asin ? backend::tables::atan_values[4*index + phase]
                     : Shift ? backend::tables::acos_values[2*index + phase] : cell.value;
    const auto p = math::add_product<Ops>(base.hi, cell.slope.hi, t);
    const double low = Ops::madd(cell.slope.lo, t, Ops::madd(cell.slope.hi, x.lo, base.lo));
    double tail;
    if constexpr (Ops::fused) tail = Ops::polynomial8(y, y * y, cell.tail);
    else {
        const auto& c = cell.tail;
        const double ordered[]{c[0],c[1],c[2],c[3],c[4],c[5],c[6],c[7]};
        tail = math::polynomial<Ops>(ordered, y);
    }
    return {p.hi, Ops::madd(y * y, tail, low + p.lo)};
}

template<bool Asin, class Ops, bool Shift = false>
RADIX_KERNEL_INLINE Pair inverse_cell(Pair x, std::uint64_t phase = 0) noexcept {
    const auto p = raw_inverse_cell<Asin, Ops, Shift>(x, phase);
    return math::fast_sum(p.hi, p.lo);
}

inline constexpr double inverse_limit = 0x1.ffp-54;  // reserve 1/1024

template<bool Acos>
inline Pair from_half(Pair a, double x) noexcept {
    if constexpr (Acos) return x < 0 ? math::offset(2, Pair{-2*a.hi, -2*a.lo})
                                    : Pair{2*a.hi, 2*a.lo};
    else return math::offset(1, Pair{-2*a.hi, -2*a.lo});
}

template<class Ops, bool Acos>
RADIX_COLD double inverse_slow(double x) noexcept {
    const double ax = std::abs(x);
    double quick;
    if (origin::refine<Acos ? backend::Op::acos : backend::Op::asin, Ops>(x, quick)) return quick;
    Pair r{ax, 0};
    if (ax > 0.5) {
        const double t = (1 - ax) * 0.5;
        r = math::corrected_root<Ops>(t, scalar_sqrt(t));
    }
    if (ax > 0.9375) {
        const auto a = from_half<Acos>(inverse_cell<true, Ops>(r), x);
        if (within_limit(a, inverse_limit)) return Acos ? a.hi : copy_sign(a.hi, x);
    }
    const auto a = refine<Ops>(Series::arcsine, r);
    const auto v = ax > 0.5 ? from_half<Acos>(a, x)
        : (Acos ? math::offset(1, x < 0 ? a : Pair{-a.hi, -a.lo}) : a);
    if (!within_limit(v, refined_limit))
        return exact_trig(Acos ? backend::Op::acos : backend::Op::asin, x);
    return Acos ? v.hi : copy_sign(v.hi, x);
}

template<class Ops, bool Acos>
double inverse(double x) noexcept {
    const double ax = std::abs(x);
    if (!(ax <= 0.9375)) {
        if (ax < 1) return inverse_slow<Ops, Acos>(x);
        if (ax == 1) return Acos ? (x < 0 ? pi : 0) : copy_sign(half_pi, x);
        return nan_value;
    }
    constexpr auto kind = Acos ? backend::Op::acos : backend::Op::asin;
    if (ax < origin::direct_limit<kind>) return origin::direct<kind>(x);
    const auto v = inverse_cell<true, Ops, Acos>({ax,0}, std::bit_cast<std::uint64_t>(x)>>63);
    if (!within_limit(v, inverse_limit)) return inverse_slow<Ops, Acos>(x);
    return Acos ? toggle_sign(v.hi, x, 1) : copy_sign(v.hi, x);
}

template<class Ops, bool Binary>
RADIX_COLD double angle_refined(double y, double x, double n, double d, bool swap, bool negative) noexcept {
    if (!swap && !negative && n <= origin::radius * d && n >= 0x1p-27 * d) {
        // An exact ratio has the same rounding problem as atan(r).
        const double ratio = n / d;
        double quick;
        if (Ops::difference(n, ratio, d) == 0 &&
            origin::refine<backend::Op::atan, Ops>(ratio, quick))
            return copy_sign(quick, y);
    }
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
    if (!(a >= origin::direct_limit<backend::Op::atan>)) return origin::direct<backend::Op::atan>(x);
    if (a > 0x1p55) return copy_sign(half_pi, x);
    double quick;
    if (a <= 0x1p-7 && small_angle<backend::Op::atan, Ops>(x, quick)) return quick;
    const bool swap = a > 1;
    double n, d, q;
    if constexpr (Ops::fused) {
        n = Ops::minimum(a, 1.);
        d = Ops::maximum(a, 1.);
        q = Ops::minimum(a, 1./a);
    } else {
        n = swap ? 1. : a;
        d = swap ? a : 1.;
        q = n / d;
    }
    const double w = q;  // q is the reciprocal when d != 1, otherwise the residual is zero.
    const auto v = inverse_cell<false, Ops>({q, Ops::difference(n,q,d)*w}, swap);
    if (!within_limit(v, inverse_limit))
        return angle_refined<Ops, false>(x, 1., n, d, swap, false);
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
    double n, d;
    if constexpr (Ops::fused) {
        n = Ops::minimum(ax, ay);
        d = Ops::maximum(ax, ay);
    } else {
        n = swap ? ax : ay;
        d = swap ? ay : ax;
    }
    if (d == inf || n <= d * 0x1p-56) {
        if (swap) return copy_sign(half_pi, y);
        return copy_sign(x < 0 ? pi : tiny_ratio(n, d), y);
    }
    if (d > 0x1p500) { n *= 0x1p-600; d *= 0x1p-600; }
    if (d < 0x1p-500) { n *= 0x1p600; d *= 0x1p600; }
    const double w = 1. / d, q = n*w;
    const Pair r{q, Ops::difference(n, q, d)*w};
    const bool negative = x < 0;
    const auto phase = 2*(std::bit_cast<std::uint64_t>(x) >> 63) + swap;
    if (!phase && q < origin::direct_limit<backend::Op::atan> && r.lo == 0.)
        return copy_sign(origin::direct<backend::Op::atan>(q), y);
    const auto v = inverse_cell<false, Ops>(r, phase);
    if (!within_limit(v, inverse_limit)) return angle_refined<Ops, true>(y, x, n, d, swap, negative);
    return copy_sign(v.hi, y);
}

}  // namespace radix::elementary::detail
