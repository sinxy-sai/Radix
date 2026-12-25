#include <radix/core/strides.hpp>
#include <algorithm>
#include <utility>

namespace radix {

bool non_overlapping(const Shape& shape, const Strides& strides) {
    const auto range = offset_range(shape, strides);
    if (range.last < 0 || is_contiguous(shape, strides)) return true;
    // Sufficient test for a one-to-one write layout, including permutations
    // and reversed or padded slices. Reject ambiguous layouts before writing.
    std::vector<std::pair<std::size_t, std::size_t>> axes;
    for (std::size_t i = 0; i < shape.size(); ++i) {
        if (shape[i] <= 1) continue;
        const auto s = strides[i];
        axes.emplace_back(static_cast<std::size_t>(s < 0 ? -s : s), shape[i]);
    }
    std::sort(axes.begin(), axes.end());
    std::size_t width = 1;
    for (auto [step, n] : axes) {
        if (step < width) return false;
        width += (n - 1) * step;
    }
    return true;
}

}  // namespace radix
