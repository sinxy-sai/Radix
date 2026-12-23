#pragma once

#include <radix/elementary.hpp>
#include "backend/dispatch.hpp"
#include "backend/trig_kernel.hpp"
#include "reduction.hpp"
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

// 2^-27 <= |x| <= 2^-7. Compute the small correction first. Even
// without FMA its rounding error is suppressed by x^2 <= 2^-14.
// Reserve 1/512 of a spacing at each midpoint for evaluation and
// truncation error. Ambiguous inputs use the full compensated kernel.
template<backend::Op Kernel, class Ops>
RADIX_KERNEL_INLINE bool small_angle(double x, double& value) noexcept {
    using backend::Op;
    constexpr bool cosine = Kernel == Op::cos;
    struct Series { double c0, c1, c2, c3; };
    constexpr auto c = []() -> Series {
        if constexpr (Kernel == Op::sin) return {-1. / 6, 1. / 120, -1. / 5040, 1. / 362880};
        if constexpr (Kernel == Op::cos) return {-0.5, 1. / 24, -1. / 720, 1. / 40320};
        if constexpr (Kernel == Op::tan) return {1. / 3, 2. / 15, 17. / 315, 62. / 2835};
        if constexpr (Kernel == Op::atan) return {-1. / 3, 1. / 5, -1. / 7, 1. / 9};
    }();
    const double z = x * x;
    const double p = Ops::madd(z * z, Ops::madd(z, c.c3, c.c2), Ops::madd(z, c.c1, c.c0));
    const auto s = math::fast_sum(cosine ? 1. : x, (cosine ? z : x * z) * p);
    // At a power of two the smaller spacing is the one below it.
    const auto previous = std::bit_cast<std::uint64_t>(std::abs(s.hi)) - 1;
    const auto unit = std::bit_cast<double>(previous & 0x7ff0000000000000ULL);
    value = s.hi;
    return std::abs(s.lo) < 0x1.fep-54 * unit;
}

template<class Ops, bool Cosine>
double circular(double x) noexcept {
    if (!(std::abs(x) < inf)) return nan_value;
    if (std::abs(x) < 0x1p-27) return Cosine ? 1.0 : x;
    double quick;
    constexpr auto fn = Cosine ? backend::Op::cos : backend::Op::sin;
    if (std::abs(x) <= 0x1p-7 && small_angle<fn, Ops>(x, quick)) return quick;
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
    const double s = scalar_sqrt(t);
    const auto a = math::asin_small<Ops>(math::corrected_root<Ops>(t, s));
    const Pair minus_twice{-2 * a.hi, -2 * a.lo};
    if constexpr (Acos) return x < 0 ? offset(2, minus_twice).hi : 2 * a.hi;
    return copy_sign(offset(1, minus_twice).hi, x);
}

template<class Ops>
double tangent(double x) noexcept {
    if (!(std::abs(x) < inf)) return nan_value;
    if (std::abs(x) < 0x1p-27) return x;
    double quick;
    if (std::abs(x) <= 0x1p-7 && small_angle<backend::Op::tan, Ops>(x, quick)) return quick;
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
    double quick;
    if (a <= 0x1p-7 && small_angle<backend::Op::atan, Ops>(x, quick)) return quick;
    if (a <= 1) return copy_sign(atan_unit<Ops>(a, 1).hi, x);
    const auto t = atan_unit<Ops>(1, a);
    return copy_sign(offset(1, Pair{-t.hi, -t.lo}).hi, x);
}

}  // namespace radix::elementary::detail
