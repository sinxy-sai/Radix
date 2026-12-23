#pragma once

#include "backend/trig_kernel.hpp"

#include <cmath>

namespace radix::elementary::detail {

struct ReducedAngle {
    unsigned quadrant;
    backend::math::Split<double> remainder;
};

[[nodiscard]] ReducedAngle fixed_point_reduce(double x) noexcept;

// Precondition: x is finite and nonnegative. x = n*pi/2 + r, |r| <= pi/4.
[[nodiscard]] RADIX_KERNEL_INLINE ReducedAngle reduce_angle(double x) noexcept {
    if (x <= constants::pi<double> / 4) return {0, {x, 0}};
    if (x >= 0x1p20) return fixed_point_reduce(x);
    const unsigned n = static_cast<unsigned>(x * backend::math::two_over_pi + 0.5);
    const auto r = backend::math::subtract_quadrants(x, static_cast<double>(n));
    // Cancellation close to a multiple of pi/2 needs more reduction bits.
    if (std::abs(r.hi) < 0x1p-27) return fixed_point_reduce(x);
    return {n & 3u, r};
}

}  // namespace radix::elementary::detail
