#pragma once

#include <radix/core/shape.hpp>

namespace radix {

// Strides and offsets count elements, including for reversed axes.
using Strides = std::vector<std::ptrdiff_t>;
struct OffsetRange { std::ptrdiff_t first, last; };
[[nodiscard]] Strides contiguous_strides(const Shape& shape);
[[nodiscard]] bool is_contiguous(const Shape& shape, const Strides& strides);
[[nodiscard]] OffsetRange offset_range(const Shape& shape, const Strides& strides);
[[nodiscard]] std::ptrdiff_t stride_product(std::ptrdiff_t step, std::ptrdiff_t scale);
[[nodiscard]] bool non_overlapping(const Shape& shape, const Strides& strides);

struct Layout {
    Shape shape;
    Strides strides;
};

}  // namespace radix
