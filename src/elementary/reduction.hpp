#pragma once

#include "backend/compensated.hpp"

namespace radix::elementary::detail {

struct ReducedAngle {
    unsigned quadrant;
    backend::math::Split<double> remainder;
};

// Precondition: x is finite and nonnegative. x = n*pi/2 + r, |r| <= pi/4.
[[nodiscard]] ReducedAngle reduce_angle(double x) noexcept;

}  // namespace radix::elementary::detail
