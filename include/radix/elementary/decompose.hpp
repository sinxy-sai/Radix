#pragma once

#include <radix/core/types.hpp>
#include <bit>
#include <cmath>
#include <limits>
#include <type_traits>
#include <utility>

namespace radix::elementary {

// Scale the stored significand directly. Normal inputs and results need
// only a change of exponent. Round once on the subnormal grid at the end.
template <Real T> [[nodiscard]] constexpr T ldexp(T x, int exponent) noexcept {
    using U = std::conditional_t<std::same_as<T, float>, std::uint32_t, std::uint64_t>;
    constexpr int fraction = std::numeric_limits<T>::digits - 1;
    constexpr int maximum = 2 * std::numeric_limits<T>::max_exponent - 1;
    constexpr U sign = U{1} << (sizeof(T) * 8 - 1);
    constexpr U one = U{1} << fraction;
    const U raw = std::bit_cast<U>(x);
    int e = static_cast<int>((raw & ~sign) >> fraction);
    if (e == maximum || !(raw & ~sign)) return x;
    const U s = raw & sign;
    U m = raw & (one - 1);
    if (e == 0) {
        const int shift = fraction + 1 - static_cast<int>(std::bit_width(m));
        e = 1 - shift;
        m = (m << shift) & (one - 1);
    }
    if (exponent >= maximum - e) return std::bit_cast<T>(s | (U{maximum} << fraction));
    if (exponent < -fraction - e) return std::bit_cast<T>(s);
    e += exponent;
    if (e > 0) return std::bit_cast<T>(s | (static_cast<U>(e) << fraction) | m);
    m |= one;
    const auto shift = 1 - e;
    const auto midpoint = U{1} << (shift - 1);
    const U rounded = (m + midpoint - 1 + ((m >> shift) & 1)) >> shift;
    return std::bit_cast<T>(s | rounded);
}
template <Real T> [[nodiscard]] constexpr T scalbn(T x, int exponent) noexcept {
    return elementary::ldexp(x, exponent);
}
template <Real T> [[nodiscard]] constexpr std::pair<T, std::int32_t> frexp(T x) noexcept {
    using U = std::conditional_t<std::same_as<T, float>, std::uint32_t, std::uint64_t>;
    constexpr int fraction = std::numeric_limits<T>::digits - 1;
    constexpr int bias = std::numeric_limits<T>::max_exponent - 1;
    constexpr U sign = U{1} << (sizeof(T) * 8 - 1);
    constexpr U mask = (U{1} << fraction) - 1;
    const U bits = std::bit_cast<U>(x);
    int e = static_cast<int>((bits & ~sign) >> fraction);
    if (e == 2 * bias + 1 || !(bits & ~sign)) return {x, 0};
    U m = bits & mask;
    if (!e) {
        const auto shift = fraction + 1 - static_cast<int>(std::bit_width(m));
        e = 1 - shift;
        m = (m << shift) & mask;
    }
    return {std::bit_cast<T>((bits & sign) | (U{bias - 1} << fraction) | m), e - bias + 1};
}
template <Real T> [[nodiscard]] std::pair<T, T> modf(T x) noexcept;

} // namespace radix::elementary
