#pragma once

#include <radix/elementary.hpp>
#include "backend/dispatch.hpp"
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

// 2^-27 <= |x| <= 2^-7. Compute the small correction first. Even
// without FMA its rounding error is suppressed by x^2 <= 2^-14.
// Reserve 1/512 of a spacing at each midpoint for evaluation and
// truncation error. Ambiguous inputs use the full compensated kernel.
template<backend::Op Kernel, class Ops>
RADIX_KERNEL_INLINE bool small_angle(double x, double& value) noexcept {
    using backend::Op;
    constexpr bool cosine = Kernel == Op::cos;
    struct ShortSeries { double c0, c1, c2, c3; };
    constexpr auto c = []() -> ShortSeries {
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

// The quadrant varies even for adjacent inputs. Select the leading
// factor and the coefficients without branching on its low bit.
template<class Ops>
RADIX_KERNEL_INLINE Pair choose_pair(unsigned bit, Pair a, Pair b) noexcept {
    if constexpr (Ops::fused)
        return {Ops::select(bit, a.hi, b.hi), Ops::select(bit, a.lo, b.lo)};
    else return bit ? a : b;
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
    const Pair leading = choose_pair<Ops>(phase & 1u, {1., 0.}, r);
    auto v = math::circular_series<Ops>(leading, z, phase & 1u);
    if (ambiguous<Ops>(v, r.hi, math::circular_guard))
        v = refine<Ops>((phase & 1u) ? Series::cosine : Series::sine, r);
    return toggle_sign(v.hi, Cosine ? 0. : x, phase >> 1);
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
double tangent(double x) noexcept {
    if (!(std::abs(x) < inf)) return nan_value;
    if (std::abs(x) < 0x1p-27) return x;
    double quick;
    if (std::abs(x) <= 0x1p-7 && small_angle<backend::Op::tan, Ops>(x, quick)) return quick;
    const auto [q, r] = detail::reduce_angle(std::abs(x));
    const auto z = math::raw_product<Ops>(r, r);
    const auto s = math::sine<Ops>(r, z), c = math::cosine<Ops>(z);
    const auto ratio = [q](Pair a, Pair b) {
        return math::quotient<Ops>(choose_pair<Ops>(q & 1u, b, a), choose_pair<Ops>(q & 1u, a, b));
    };
    auto t = ratio(s, c);
    if (ambiguous<Ops>(t, r.hi, math::circular_guard))
        t = ratio(refine<Ops>(Series::sine, r), refine<Ops>(Series::cosine, r));
    return toggle_sign(t.hi, x, q & 1u);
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
