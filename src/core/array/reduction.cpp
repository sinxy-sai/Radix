#include <radix/core/reduction.hpp>

namespace radix {
namespace {

void append(Layout& l, std::size_t extent, std::ptrdiff_t step) {
    if (extent == 1) return;
    if (extent && !l.shape.empty()) {
        const auto n = static_cast<std::ptrdiff_t>(extent);
        const auto prev = l.strides.back();
        if (prev % n == 0 && prev / n == step) {
            l.shape.back() *= extent;
            l.strides.back() = step;
            return;
        }
    }
    l.shape.push_back(extent);
    l.strides.push_back(step);
}

std::ptrdiff_t position(const Layout& l, std::size_t i) noexcept {
    std::ptrdiff_t result = 0;
    for (auto k = l.shape.size(); k-- && i;) {
        if (!k) return result + static_cast<std::ptrdiff_t>(i) * l.strides[0];
        result += static_cast<std::ptrdiff_t>(i % l.shape[k]) * l.strides[k];
        i /= l.shape[k];
    }
    return result;
}

}  // namespace

ReductionPlan::ReductionPlan(const Layout& src, const std::optional<Axes>& axes, bool keepdims) : input_(src) {
    (void)offset_range(src.shape, src.strides);
    std::vector<bool> selected(src.shape.size(), !axes);
    if (axes) for (auto ax : *axes) {
        auto i = normalize_axis(ax, src.shape.size());
        if (selected[i]) throw ShapeError("duplicate reduction axis");
        selected[i] = true;
    }
    for (std::size_t i = 0; i < src.shape.size(); ++i) {
        append(selected[i] ? inner_ : outer_, src.shape[i], src.strides[i]);
        if (!selected[i] || keepdims) output_.push_back(selected[i] ? 1 : src.shape[i]);
    }
    rows_ = element_count(output_);
    length_ = element_count(inner_.shape);
}

std::ptrdiff_t ReductionPlan::base(std::size_t row) const noexcept { return position(outer_, row); }
std::ptrdiff_t ReductionPlan::offset(std::size_t i) const noexcept { return position(inner_, i); }

}  // namespace radix
