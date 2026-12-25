#pragma once

#include "backend/compensated.hpp"
#include <radix/elementary/dispatch.hpp>

#include <bit>
#include <cmath>
#include <cstdint>

namespace radix::elementary::detail::single::small {

// All runtime arithmetic here is binary32. Enclose the correction before
// the final FMA, so there is only one rounding of the leading term. See
// accuracy/bounds.py for the omitted terms and floating-point budgets.
constexpr float log_radius = 0x1p-10f;
constexpr float odd_radius = 0x1p-5f;
constexpr float correction_guard = 0x1p-20f;
constexpr float split_guard = 0x1p-44f;
constexpr float linear_limit = 0x1p-25f;
constexpr float odd_limit = 0x1p-16f;

inline bool near_one(float x) noexcept {
    constexpr auto lo = std::bit_cast<std::uint32_t>(1.f - log_radius);
    constexpr auto hi = std::bit_cast<std::uint32_t>(1.f + log_radius);
    return std::bit_cast<std::uint32_t>(x) - lo <= hi - lo;
}

enum class Series { natural, binary, decimal, expm1 };

// log(1+x) or exp(x)-1 through x^4. Split the linear coefficient at
// compile time, particularly important for base 2 and base 10.
template<Series Kind, auto Member>
RADIX_COLD float series(float arg) noexcept {
    constexpr bool around_one = Member != &Functions::log1p && Member != &Functions::expm1;
    const float x = around_one ? arg - 1.f : arg;
    constexpr bool exp = Kind == Series::expm1;
    constexpr double scale = Kind == Series::binary ? 0x1.71547652b82fep+0 :
                             Kind == Series::decimal ? 0x1.bcb7b1526e50ep-2 : 1.;
    constexpr float high = static_cast<float>(scale);
    constexpr float low = static_cast<float>(scale - high);
    const float a = std::abs(x);
    if constexpr (exp) {
        if (!(a <= log_radius)) return fallback_single<Member>(arg);
    }
    if (a <= linear_limit) return x;  // Nonzero x-1 in scaled logs is >= 2^-24.
    const float q = std::fma(x, exp ? 1.f/24 : -.25f * high, exp ? 1.f/6 : high/3);
    const float p = std::fma(x, q, exp ? .5f : -.5f * high);
    const float correction = x * std::fma(x, p, low);
    const float radius = a * std::fma(a, correction_guard, split_guard);
    const float lo = std::fma(x, high, correction - radius);
    const float hi = std::fma(x, high, correction + radius);
    if (lo == hi) return lo;
    return fallback_single<Member>(arg);
}

// Fold the small interval and the exceptional range into one branch.
// Unsigned wraparound catches magnitudes at or below the lower limit.
inline bool outside_grid(float x, float upper, float lower = odd_radius) noexcept {
    const auto first = std::bit_cast<std::uint32_t>(lower) + 1;
    const auto word = std::bit_cast<std::uint32_t>(x) & 0x7fffffffu;
    return word - first > std::bit_cast<std::uint32_t>(upper) - first;
}

enum class Odd { sin, tan, asin, atan };

template<Odd Kind, auto Member>
RADIX_COLD float odd(float x) noexcept {
    if (std::abs(x) <= odd_limit) return x;
    if (!(std::abs(x) <= odd_radius)) return fallback_single<Member>(x);
    constexpr float cubic = Kind == Odd::sin ? -1.f/6 : Kind == Odd::tan ? 1.f/3 :
                            Kind == Odd::asin ? 1.f/6 : -1.f/3;
    constexpr float fifth = Kind == Odd::sin ? 1.f/120 : Kind == Odd::tan ? 2.f/15 :
                            Kind == Odd::asin ? 3.f/40 : 1.f/5;
    const float z = x * x;
    const float correction = z * std::fma(z, fifth, cubic);
    const float radius = z * correction_guard;
    const float lo = std::fma(x, correction - radius, x);
    const float hi = std::fma(x, correction + radius, x);
    if (lo == hi) return lo;
    return fallback_single<Member>(x);
}

}  // namespace radix::elementary::detail::single::small
