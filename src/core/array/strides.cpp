#include <radix/core/strides.hpp>
#include <radix/core/memory.hpp>
#include <limits>

namespace radix {

Strides contiguous_strides(const Shape& shape) {
    Strides result(shape.size());
    std::size_t step = 1;
    for (auto i = shape.size(); i-- > 0;) {
        result[i] = static_cast<std::ptrdiff_t>(step);
        step = memory::checked_product(step, shape[i] ? shape[i] : 1);
    }
    return result;
}

bool is_contiguous(const Shape& shape, const Strides& strides) {
    if (shape.size() != strides.size()) throw ShapeError("rank and strides differ");
    if (!element_count(shape)) return true;
    std::ptrdiff_t step = 1;
    for (auto i = shape.size(); i-- > 0;) {
        if (shape[i] > 1 && strides[i] != step) return false;
        step *= static_cast<std::ptrdiff_t>(shape[i]);
    }
    return true;
}

std::ptrdiff_t stride_product(std::ptrdiff_t a, std::ptrdiff_t b) {
    // Avoid negating PTRDIFF_MIN in signed arithmetic.
    const auto magnitude = [](std::ptrdiff_t v) { return v < 0 ? std::size_t{0} - std::size_t(v) : std::size_t(v); };
    auto product = static_cast<std::ptrdiff_t>(memory::checked_product(magnitude(a), magnitude(b)));
    return (a < 0) != (b < 0) ? -product : product;
}

OffsetRange offset_range(const Shape& shape, const Strides& strides) {
    if (shape.size() != strides.size()) throw ShapeError("rank and strides differ");
    if (!element_count(shape)) return {0, -1};
    OffsetRange range{};
    constexpr auto max = std::numeric_limits<std::ptrdiff_t>::max();
    for (std::size_t i = 0; i < shape.size(); ++i) {
        const auto delta = stride_product(strides[i], static_cast<std::ptrdiff_t>(shape[i]-1));
        if ((delta < 0 && range.first < -max - delta) || (delta > 0 && range.last > max - delta))
            throw SizeOverflowError("strided offsets overflow");
        if (delta < 0) range.first += delta;
        else range.last += delta;
    }
    if (range.last >= max + range.first) throw SizeOverflowError("strided span too large");
    return range;
}

}  // namespace radix
