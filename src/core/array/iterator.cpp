#include <radix/core/iterator.hpp>

namespace radix {

IterationPlan::IterationPlan(std::span<const Layout* const> inputs, const Layout& output) {
    if (inputs.empty()) throw ShapeError("iteration requires an input");
    for (auto* input : inputs) {
        if (!input) throw ShapeError("missing array layout");
        (void)offset_range(input->shape, input->strides);
        shape_ = broadcast_shape(shape_, input->shape);
    }
    if (output.shape != shape_) throw ShapeError("incorrect elementwise output dimensions");
    if (!non_overlapping(shape_, output.strides)) throw ShapeError("output elements overlap");
    steps_.reserve(inputs.size() + 1);
    for (auto* input : inputs) steps_.push_back(broadcast_strides(*input, shape_));
    steps_.push_back(output.strides);
    collapse();
}

IterationPlan::IterationPlan(Shape shape, std::vector<Strides> inputs)
    : shape_(std::move(shape)), steps_(std::move(inputs)) {
    if (steps_.empty()) throw ShapeError("iteration requires an input");
    for (const auto& strides:steps_) (void)offset_range(shape_,strides);
    steps_.push_back(contiguous_strides(shape_));
    collapse();
}

void IterationPlan::collapse() {
    const auto n=element_count(shape_);
    if (!n) return;
    for (auto i = shape_.size(); i-- > 0;) {
        if (shape_[i] != 1) continue;
        shape_.erase(shape_.begin() + i);
        for (auto& steps : steps_) steps.erase(steps.begin() + i);
    }
    if (shape_.empty()) {
        shape_.push_back(1);
        for (auto& steps : steps_) steps.push_back(1);
    }
    // Put the smallest output stride innermost. The common C-order case
    // needs neither a permutation vector nor any swaps.
    auto magnitude = [](std::ptrdiff_t s) { return s < 0 ? -s : s; };
    for (std::size_t i = 1; i < shape_.size(); ++i) {
        for (auto j = i; j && magnitude(steps_.back()[j]) > magnitude(steps_.back()[j-1]); --j) {
            std::swap(shape_[j], shape_[j-1]);
            for (auto& s : steps_) std::swap(s[j], s[j-1]);
        }
    }
    // Use division to test adjacency without overflowing a signed stride.
    for (auto i = shape_.size() - 1; i > 0; --i) {
        const auto extent = static_cast<std::ptrdiff_t>(shape_[i]);
        bool merge = true;
        for (auto& s : steps_)
            if (s[i-1] % extent || s[i-1] / extent != s[i]) { merge = false; break; }
        if (!merge) continue;
        shape_[i] *= shape_[i-1];
        shape_.erase(shape_.begin() + i-1);
        for (auto& s : steps_) s.erase(s.begin() + i-1);
    }
    width_ = shape_.back();
    blocks_ = n / width_;
}

std::ptrdiff_t IterationPlan::offset(std::size_t operand, std::size_t block) const noexcept {
    std::ptrdiff_t result = 0;
    const auto& steps = steps_[operand];
    for (auto i = shape_.size() - 1; i-- > 0 && block;) {
        result += static_cast<std::ptrdiff_t>(block % shape_[i]) * steps[i];
        block /= shape_[i];
    }
    return result;
}

}  // namespace radix
