#pragma once

#include "core/backend/compensated.hpp"
#include <bit>
#include <cmath>
#include <cstdint>

namespace radix::backend::math {

// Multiply by the binade of the predecessor to obtain a distance
// strictly inside both rounding breakpoints. See accuracy/bounds.py.
inline constexpr double log_limit = 0x1.fep-54;       // 1/512
inline constexpr double far_log_limit = 0x1.fff8p-54; // 1/32768 when |log(x)| >= 1/8
inline constexpr double exp_limit = 0x1.fffp-54;      // 1/16384
inline constexpr double expm1_limit = 0x1.ffp-54;     // 1/1024
inline constexpr double power_limit = 0x1.ffep-54;    // 1/8192 for |y log(x)| <= 8
inline constexpr double large_power_limit = 0x1.f8p-54; // 1/128
inline constexpr double refined_limit = 0x1.fffffcp-54; // 1/2^24

// The unscaled high word and the resulting bound must both be normal.
RADIX_KERNEL_INLINE bool within_limit(Split<double> v, double limit) noexcept {
    const auto previous = std::bit_cast<std::uint64_t>(std::abs(v.hi)) - 1;
    const auto exponent = previous & 0x7ff0000000000000ULL;
    const auto bound = exponent + std::bit_cast<std::uint64_t>(limit) - 0x3ff0000000000000ULL;
    return std::bit_cast<std::uint64_t>(std::abs(v.lo)) < bound;
}

}  // namespace radix::backend::math
