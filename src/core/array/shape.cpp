#include <radix/core/shape.hpp>
#include <radix/core/memory.hpp>
#include <algorithm>

namespace radix {

std::size_t element_count(std::span<const std::size_t> shape) {
    std::size_t count = 1;
    bool empty = false;
    for (auto n : shape) {
        empty |= n == 0;
        // Even an empty array must be able to represent the other axes.
        count = memory::checked_product(count, std::max<std::size_t>(1, n));
    }
    return empty ? 0 : count;
}

std::size_t normalize_axis(std::ptrdiff_t axis, std::size_t rank) {
    if (axis < 0) axis += static_cast<std::ptrdiff_t>(rank);
    if (axis < 0 || static_cast<std::size_t>(axis) >= rank) throw ShapeError("axis out of range");
    return static_cast<std::size_t>(axis);
}

}  // namespace radix
