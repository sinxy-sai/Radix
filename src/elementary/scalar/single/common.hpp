#pragma once

#include "core/backend/compensated.hpp"
#include <radix/elementary/detail/dispatch.hpp>
#ifdef RADIX_HAS_FMA
#include "elementary/kernels/fma_ops.hpp"
#endif

#include <bit>
#include <cmath>
#include <cstdint>

namespace radix::elementary::detail::single {

using backend::math::rounding_bias;

inline double fma_step(double a, double b, double c) noexcept {
#ifdef RADIX_HAS_FMA
    return std::fma(a, b, c);
#else
    return a * b + c;
#endif
}

// For normal binary32 results the low 29 bits of a binary64 candidate
// locate it relative to the nearest midpoint. This also works for a
// negative candidate or an exact zero. Include a margin on both sides.
template <class Fn>
RADIX_KERNEL_INLINE float checked_normal(double value, unsigned margin, Fn retry) noexcept {
    constexpr unsigned half = 1u << 28;
    const unsigned low = static_cast<unsigned>(std::bit_cast<std::uint64_t>(value)) & (2 * half - 1);
    if (low - half + margin > 2 * margin) return static_cast<float>(value);
    return static_cast<float>(retry());
}

template <class Fn>
RADIX_KERNEL_INLINE float checked(double v, double radius, Fn retry, std::uint32_t sign = 0) noexcept {
    // Bound both conversions together. Every caller uses a radius
    // above 2^-40, so equal endpoints cannot be opposite signed zeros.
#ifdef RADIX_HAS_FMA
    const auto pair = _mm_cvtpd_ps(_mm_add_pd(_mm_set1_pd(v), _mm_set_pd(radius, -radius)));
    const auto other = _mm_shuffle_ps(pair, pair, _MM_SHUFFLE(1, 1, 1, 1));
    const float lo = _mm_cvtss_f32(pair), hi = _mm_cvtss_f32(other);
#else
    const float lo = static_cast<float>(v - radius);
    const float hi = static_cast<float>(v + radius);
#endif
    if (lo == hi) return std::bit_cast<float>(std::bit_cast<std::uint32_t>(lo) ^ sign);
    return static_cast<float>(retry());
}

} // namespace radix::elementary::detail::single
