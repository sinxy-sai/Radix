#pragma once

#include "backend/trig_kernel.hpp"

#include <bit>
#include <cmath>
#include <cstdint>

namespace radix::elementary::detail {

struct ReducedAngle {
    unsigned quadrant;
    backend::math::Split<double> remainder;
};

[[nodiscard]] ReducedAngle fixed_point_reduce(double x) noexcept;

// Positive normal x >= 2^20. Index modulo 1024, remainder in units
// of pi/512. Only used in the first pass.
struct TableFraction {
    unsigned index;
    backend::math::Split<double> fraction;
};
[[nodiscard]] TableFraction table_fraction(double x) noexcept;

// Precondition: x is finite and nonnegative. x = n*pi/2 + r, |r| <= pi/4.
[[nodiscard]] RADIX_KERNEL_INLINE ReducedAngle reduce_angle(double x) noexcept {
    if (x >= 0x1p20) return fixed_point_reduce(x);
    constexpr double bias = backend::math::rounding_bias;
    const double encoded = x * backend::math::two_over_pi + bias;
    const auto r = backend::math::subtract_quadrants(x, encoded - bias);
    // Cancellation close to a multiple of pi/2 needs more reduction bits.
    if (std::abs(r.hi) < 0x1p-27 && x > 1) return fixed_point_reduce(x);
    return {static_cast<unsigned>(std::bit_cast<std::uint64_t>(encoded) & 3), r};
}

}  // namespace radix::elementary::detail
