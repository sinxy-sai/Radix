#pragma once

#include <radix/core/types.hpp>
#include <bit>
#include <cstdint>

#if defined(__x86_64__) || defined(_M_X64)
#include <emmintrin.h>
#endif

namespace radix::elementary {

#if defined(__x86_64__) || defined(_M_X64)
// SSE2 is part of the x86-64 baseline. Round directly in the input
// format. The upper lanes are discarded, so broadcasting lets MSVC
// use the input register directly instead of clearing the upper lanes.
template <Real T> [[nodiscard]] inline T sqrt(T x) noexcept {
    if constexpr (std::same_as<T, float>)
        return _mm_cvtss_f32(_mm_sqrt_ss(_mm_set1_ps(x)));
    else
        return _mm_cvtsd_f64(_mm_sqrt_sd(_mm_setzero_pd(), _mm_set1_pd(x)));
}
#else
template <Real T> [[nodiscard]] T sqrt(T x) noexcept;
#endif

namespace detail {
inline constexpr std::uint64_t float_tail = (std::uint64_t{1} << 29) - 1;
inline constexpr std::uint64_t float_midpoint = std::uint64_t{1} << 28;
float finish_hypot(double xx, double yy, double root) noexcept;
double hypotenuse(double x, double y) noexcept;
} // namespace detail

template <Real T> [[nodiscard]] inline T hypot(T x, T y) noexcept {
    if constexpr (std::same_as<T, float>) {
        // Squares of binary32 inputs and squared rounding midpoints
        // are exact in binary64. Both roundings (sum and sqrt) are
        // monotone, so only landing on a midpoint can change the result.
        const double xx = double(x) * x, yy = double(y) * y;
#if defined(__x86_64__) || defined(_M_X64)
        // The packed instruction has no dependency on an old upper lane.
        const double r = _mm_cvtsd_f64(_mm_sqrt_pd(_mm_set_sd(xx + yy)));
#else
        const double r = elementary::sqrt(xx + yy);
#endif
        // Below the normal range, in units of 2^-149 the sum of squares
        // is an exact integer < 2^46. A midpoint square is at least 1/4
        // away, much farther than the error of the binary64 root.
        const auto bits = std::bit_cast<std::uint64_t>(r);
        if ((bits & detail::float_tail) != detail::float_midpoint && bits <= 0x7ff0000000000000ULL)
            return static_cast<float>(r);
        return detail::finish_hypot(xx, yy, r);
    } else {
        return detail::hypotenuse(x, y);
    }
}

template <Real T> [[nodiscard]] T cbrt(T x) noexcept;

} // namespace radix::elementary
