#pragma once

#include <radix/elementary.hpp>
#include "backend/trig_kernel.hpp"
#include "reduction.hpp"
#include "scalar_sign.hpp"

#include <cmath>

#if defined(__x86_64__) || defined(_M_X64)
#include <emmintrin.h>
#endif

namespace radix::elementary::detail {

namespace math = backend::math;
using Pair = math::Split<double>;
inline constexpr double pi = constants::pi<double>;
inline constexpr double half_pi = math::half_pi;
inline constexpr double nan_value = constants::quiet_nan<double>;
inline constexpr double inf = constants::infinity<double>;

template<class Ops, bool Cosine>
double circular(double x) noexcept {
    if (!(std::abs(x) < inf)) return nan_value;
    if (std::abs(x) < 0x1p-27) return Cosine ? 1.0 : x;
    const auto [q, r] = detail::reduce_angle(std::abs(x));
    const unsigned phase = (q + static_cast<unsigned>(Cosine)) & 3u;
    const auto z = math::raw_product<Ops>(r, r);
    const double v = (phase & 1u) ? math::cosine<Ops>(z).hi : math::sine<Ops>(r, z).hi;
    return toggle_sign(v, Cosine ? 0. : x, phase >> 1);
}

using math::offset;

// atan(n/d) for 0 <= n < d. Above tan(pi/8), reduce around pi/4
// directly from n and d so the leading quotient is never rounded twice.
template<class Ops>
RADIX_KERNEL_INLINE Pair atan_unit(double n, double d) noexcept {
    if (d == inf || n < 0x1p-30 * d) return {n / d, 0};
    if (d > 0x1p970) { n *= 0x1p-600; d *= 0x1p-600; }
    if (d < 0x1p-900) { n *= 0x1p600; d *= 0x1p600; }
    const bool shift = n > (constants::sqrt2<double> - 1) * d;
    const Pair x = shift ? math::quotient<Ops>(math::sum(n, -d), math::sum(n, d))
                         : (d == 1 ? Pair{n, 0} : math::quotient<Ops>(Pair{n, 0}, Pair{d, 0}));
    const auto a = math::atan_small<Ops>(x);
    return shift ? offset(0.5, a) : a;
}

template<class Ops>
double angle(double y, double x) noexcept {
    if (x != x || y != y) return nan_value;
    if (y == 0) return copy_sign(std::signbit(x) ? pi : 0.0, y);
    if (x == 0) return copy_sign(half_pi, y);
    const double ax = std::abs(x), ay = std::abs(y);
    Pair a;
    if (ax == ay) a = {pi / 4, math::half_pi_low / 2};  // Includes infinities.
    else if (ay < ax) a = atan_unit<Ops>(ay, ax);
    else {
        const auto t = atan_unit<Ops>(ax, ay);
        a = offset(1, Pair{-t.hi, -t.lo});
    }
    if (x < 0) a = offset(2, Pair{-a.hi, -a.lo});
    return copy_sign(a.hi, y);
}

template<class Ops, bool Acos>
double inverse(double x) noexcept {
    const double ax = std::abs(x);
    if (!(ax <= 1)) return nan_value;
    if (ax == 1) return Acos ? (x < 0 ? pi : 0) : copy_sign(half_pi, x);
    if (ax <= 0.5) {
        const auto a = math::asin_small<Ops>(Pair{ax, 0});
        if constexpr (!Acos) return copy_sign(a.hi, x);
        return offset(1, x < 0 ? a : Pair{-a.hi, -a.lo}).hi;
    }
    // 1-|x| is exact here. Carry the square root residual into the
    // half-angle series, especially for acos near its zero at +1.
    const double t = (1 - ax) * 0.5;
#if defined(__x86_64__) || defined(_M_X64)
    const double s = _mm_cvtsd_f64(_mm_sqrt_sd(_mm_setzero_pd(), _mm_set_sd(t)));
#else
    const double s = elementary::sqrt(t);
#endif
    const auto a = math::asin_small<Ops>(math::corrected_root<Ops>(t, s));
    const Pair minus_twice{-2 * a.hi, -2 * a.lo};
    if constexpr (Acos) return x < 0 ? offset(2, minus_twice).hi : 2 * a.hi;
    return copy_sign(offset(1, minus_twice).hi, x);
}

template<class Ops>
double tangent(double x) noexcept {
    if (!(std::abs(x) < inf)) return nan_value;
    if (std::abs(x) < 0x1p-27) return x;
    const auto [q, r] = detail::reduce_angle(std::abs(x));
    const auto z = math::raw_product<Ops>(r, r);
    const auto s = math::sine<Ops>(r, z), c = math::cosine<Ops>(z);
    const double t = (q & 1u) ? math::quotient<Ops>(c, s).hi : math::quotient<Ops>(s, c).hi;
    return toggle_sign(t, x, q & 1u);
}

template<class Ops>
double arctangent(double x) noexcept {
    const double a = std::abs(x);
    if (!(a >= 0x1p-27)) return x;  // Includes NaN and signed zero.
    if (a <= 1) return copy_sign(atan_unit<Ops>(a, 1).hi, x);
    const auto t = atan_unit<Ops>(1, a);
    return copy_sign(offset(1, Pair{-t.hi, -t.lo}).hi, x);
}

}  // namespace radix::elementary::detail
