#pragma once

#include <radix/arithmetic/detail/dispatch.hpp>
#include <radix/core/traits.hpp>
#include <bit>
#include <cmath>
#include <limits>
#include <type_traits>
#include <utility>

namespace radix::arithmetic {

// round uses nearest with ties away from zero. fmod takes the sign of x.
template <Real T> [[nodiscard]] constexpr T abs(T x) noexcept {
    // Compilers can clear the sign without leaving the floating-point registers.
    if (!std::is_constant_evaluated()) return std::abs(x);
    return std::bit_cast<T>(radix::detail::magnitude_bits(x));
}
template <Real T> [[nodiscard]] inline T trunc(T x) noexcept {
    return detail::integral<detail::Direction::trunc>(x);
}
template <Real T> [[nodiscard]] inline T floor(T x) noexcept {
    return detail::integral<detail::Direction::floor>(x);
}
template <Real T> [[nodiscard]] inline T ceil(T x) noexcept {
    return detail::integral<detail::Direction::ceil>(x);
}
template <Real T> [[nodiscard]] inline T round(T x) noexcept {
    return detail::integral<detail::Direction::round>(x);
}

template <Real T> [[nodiscard]] constexpr T add(T x, T y) noexcept {
    return x + y;
}
template <Real T> [[nodiscard]] constexpr T subtract(T x, T y) noexcept {
    return x - y;
}
template <Real T> [[nodiscard]] constexpr T multiply(T x, T y) noexcept {
    return x * y;
}
template <Real T> [[nodiscard]] constexpr T divide(T x, T y) noexcept {
    return x / y;
}

// One pass, with the same two roundings as add(multiply(x, y), z).
template <Real X, Real Y, Real Z> [[nodiscard]] inline auto multiply_add(X x, Y y, Z z) noexcept {
    using T = std::common_type_t<X, Y, Z>;
    volatile T p = static_cast<T>(x) * static_cast<T>(y);
    return p + static_cast<T>(z);
}

template <Real T> [[nodiscard]] constexpr T negate(T x) noexcept {
    return -x;
}
template <Real T> [[nodiscard]] T fma(T x, T y, T z) noexcept {
    return std::fma(x, y, z);
}
template <Real T> [[nodiscard]] constexpr T copysign(T x, T y) noexcept {
    // MSVC inlines the float overload, but calls the CRT for double.
    if constexpr (std::same_as<T, float>) {
        if (!std::is_constant_evaluated()) return std::copysign(x, y);
    }
    return std::bit_cast<T>(radix::detail::magnitude_bits(x) | radix::detail::sign_bits(y));
}
template <Real T> [[nodiscard]] constexpr T nextafter(T x, T y) noexcept {
    using U = radix::detail::RealWord<T>;
    if (x == y) return y;
    if (x != x || y != y) return x + y;
    if (x == 0) return std::bit_cast<T>(radix::detail::sign_bits(y) | U{1});
    const auto u = std::bit_cast<U>(x);
    return std::bit_cast<T>((x < y) != (x < 0) ? u + 1 : u - 1);
}
template <Real T> [[nodiscard]] inline T fmod(T x, T y) noexcept {
    if (detail::use_remainder.load(std::memory_order_relaxed)) return detail::native_remainder<false>(x, y);
    return detail::resolve_remainder<false>(x, y);
}

template <Real T> [[nodiscard]] T ieee_remainder(T x, T y) noexcept {
    if (detail::use_remainder.load(std::memory_order_relaxed)) return detail::native_remainder<true>(x, y);
    return detail::resolve_remainder<true>(x, y);
}
template <Real T> [[nodiscard]] T rint(T x) noexcept {
    return detail::integral<detail::Direction::nearest>(x);
}
namespace detail {
template <bool Min, bool IgnoreNaN, Real T> constexpr T extremum(T x, T y) noexcept {
    // On an unordered comparison the final selection returns y. A
    // single NaN test handles the other operand for each convention.
    if constexpr (IgnoreNaN) {
        if (y != y) return x;
    } else if (x != x)
        return x;
    if (x == y) return (radix::detail::sign_bits(x) != 0) == Min ? x : y;
    if constexpr (Min)
        return x < y ? x : y;
    else
        return x > y ? x : y;
}
} // namespace detail

template <Real T> [[nodiscard]] constexpr T minimum(T x, T y) noexcept {
    return detail::extremum<true, false>(x, y);
}
template <Real T> [[nodiscard]] constexpr T maximum(T x, T y) noexcept {
    return detail::extremum<false, false>(x, y);
}
template <Real T> [[nodiscard]] constexpr T fmin(T x, T y) noexcept {
    return detail::extremum<true, true>(x, y);
}
template <Real T> [[nodiscard]] constexpr T fmax(T x, T y) noexcept {
    return detail::extremum<false, true>(x, y);
}
template <Real T> [[nodiscard]] constexpr T clip(T x, T lo, T hi) noexcept {
    return minimum(maximum(x, lo), hi);
}
// Round the mathematical floor once. Computing (x - fmod(x,y)) / y
// instead can cross a half-integer after two independent roundings.
template <Real T> [[nodiscard]] T floor_divide(T x, T y) noexcept {
    using U = radix::detail::RealWord<T>;
    constexpr T inf = std::numeric_limits<T>::infinity();
    const T a = std::abs(x), b = std::abs(y);
    if (!y || !x) return x / y;
    if (!(a < inf) || y != y) return std::numeric_limits<T>::quiet_NaN();
    const bool negative = radix::detail::sign_bits(x) != radix::detail::sign_bits(y);
    if (a < b) return negative ? T{-1} : T{};
    const T ratio = a / b;
    T q = detail::integral<detail::Direction::trunc>(ratio);
    if (q != ratio) {
        if (negative) q += T{1};
    } else {
        constexpr T limit = std::same_as<T, float> ? T(0x1p24) : T(0x1p53);
        if (q <= limit) {
            // The residual sign distinguishes exact division from a
            // quotient that rounded onto an integer from either side.
            const T residual = std::fma(-q, b, a);
            if (negative && residual > 0) q += T{1};
            if (!negative && residual < 0) q -= T{1};
        } else if (const U raw = std::bit_cast<U>(q); raw & 1) {
            // Above 2^digits both midpoints are integers. Taking the
            // floor can change the nearest float only by landing exactly
            // on the midpoint of an odd candidate and its even neighbor.
            // The division residual fits in one significand. Compare
            // the distance to the midpoint, in units of the divisor.
            const T gap = q - std::bit_cast<T>(raw - 1);
            const T delta = std::fma(-q, b, a);
            if (std::fma(gap * T{.5}, b, negative ? -delta : delta) < b)
                q = std::bit_cast<T>(negative ? raw + 1 : raw - 1);
        }
    }
    return negative ? -q : q;
}

template <Real T> [[nodiscard]] T remainder(T x, T y) noexcept {
    const T r = arithmetic::fmod(x, y);
    if (!r) return arithmetic::copysign(T{}, y);
    return radix::detail::sign_bits(r) == radix::detail::sign_bits(y) ? r : r + y;
}

template <Real T> [[nodiscard]] std::pair<T, T> divmod(T x, T y) noexcept {
    return {floor_divide(x, y), arithmetic::remainder(x, y)};
}

} // namespace radix::arithmetic
