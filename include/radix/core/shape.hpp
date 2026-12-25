#pragma once

#include <cstddef>
#include <span>
#include <vector>

namespace radix {

using Shape = std::vector<std::size_t>;

// Rank zero is a scalar. A zero on any axis produces an empty layout.
[[nodiscard]] std::size_t element_count(std::span<const std::size_t> shape);
[[nodiscard]] std::size_t normalize_axis(std::ptrdiff_t axis, std::size_t rank);

}  // namespace radix
