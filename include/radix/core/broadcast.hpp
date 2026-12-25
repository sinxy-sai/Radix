#pragma once

#include <radix/core/strides.hpp>

namespace radix {

// Broadcast from the trailing axes, using zero strides for repeated values.
[[nodiscard]] Shape broadcast_shape(const Shape& a, const Shape& b);
[[nodiscard]] Strides broadcast_strides(const Layout& source, const Shape& target);

}  // namespace radix
