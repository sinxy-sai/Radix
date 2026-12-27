#pragma once

#include "common.hpp"

namespace radix::elementary::detail::single::small {

// Outside the identity ranges every nonzero result is normal in
// binary32. Bound the relative error of both polynomials, including
// non-fused evaluation, before accepting the final conversion.
constexpr double series_guard = 0x1p-41;
constexpr unsigned series_margin = 1u << 13;
static_assert(series_guard * 0x1.01p53 < series_margin);
constexpr float log_radius = 0x1p-10f;
constexpr float odd_radius = 0x1p-5f;
constexpr float linear_limit = 0x1p-25f;
constexpr float odd_limit = 0x1p-16f;

inline bool near_one(float x) noexcept {
    constexpr auto lo = std::bit_cast<std::uint32_t>(1.f - log_radius);
    constexpr auto hi = std::bit_cast<std::uint32_t>(1.f + log_radius);
    return std::bit_cast<std::uint32_t>(x) - lo <= hi - lo;
}

enum class Series { natural, binary, decimal, expm1 };

// log(1+x) or exp(x)-1 through x^4. x is exact after the
// subtraction at 1. For logs around one, |x| >= 2^-24 unless x = 0,
// in which case the polynomial itself produces exact positive zero.
template <Series Kind, auto Member> RADIX_KERNEL_INLINE float series(float arg) noexcept {
    constexpr bool around_one = Member != &Functions::log1p && Member != &Functions::expm1;
    constexpr bool exp = Kind == Series::expm1;
    constexpr double scale = Kind == Series::binary    ? 0x1.71547652b82fep+0
                             : Kind == Series::decimal ? 0x1.bcb7b1526e50ep-2
                                                       : 1.;
    const float t = around_one ? arg - 1.f : arg;
    if constexpr (exp) {
        if (!(std::abs(t) <= log_radius)) return fallback_single<Member>(arg);
    }
    if constexpr (!around_one) {
        if (std::abs(t) <= linear_limit) return t;
    }
    const double x = t;
    const double q = fma_step(x, exp ? 1. / 24 : -.25 * scale, exp ? 1. / 6 : scale / 3);
    const double p = fma_step(x, q, exp ? .5 : -.5 * scale);
    const double result = x * fma_step(x, p, scale);
    return checked_normal(result, series_margin, [=] { return fallback_single<Member>(arg); });
}

// Fold the small interval and the exceptional range into one branch.
// Unsigned wraparound catches magnitudes at or below the lower limit.
inline bool outside_grid(float x, float upper, float lower = odd_radius) noexcept {
    const auto first = std::bit_cast<std::uint32_t>(lower) + 1;
    const auto word = std::bit_cast<std::uint32_t>(x) & 0x7fffffffu;
    return word - first > std::bit_cast<std::uint32_t>(upper) - first;
}

enum class Odd { sin, tan, asin, atan };

template <Odd Kind, auto Member> RADIX_COLD float odd(float x) noexcept {
    if (!(std::abs(x) <= odd_radius)) return fallback_single<Member>(x);
    if (std::abs(x) <= odd_limit) return x;
    constexpr double cubic = Kind == Odd::sin    ? -1. / 6
                             : Kind == Odd::tan  ? 1. / 3
                             : Kind == Odd::asin ? 1. / 6
                                                 : -1. / 3;
    constexpr double fifth = Kind == Odd::sin    ? 1. / 120
                             : Kind == Odd::tan  ? 2. / 15
                             : Kind == Odd::asin ? 3. / 40
                                                 : 1. / 5;
    constexpr double seventh = Kind == Odd::sin    ? -1. / 5040
                               : Kind == Odd::tan  ? 17. / 315
                               : Kind == Odd::asin ? 5. / 112
                                                   : -1. / 7;
    const double a = x, z = a * a;
    const double p = fma_step(z * z, seventh, fma_step(z, fifth, cubic));
    const double result = fma_step(a * z, p, a);
    return checked_normal(result, series_margin, [=] { return fallback_single<Member>(x); });
}

} // namespace radix::elementary::detail::single::small
