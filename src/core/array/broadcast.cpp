#include <radix/core/broadcast.hpp>
#include <radix/core/error.hpp>
#include <algorithm>

namespace radix {

Shape broadcast_shape(const Shape& a, const Shape& b) {
    Shape result(std::max(a.size(), b.size()), 1);
    for (const auto* shape : {&a, &b}) {
        auto offset = result.size() - shape->size();
        for (auto extent : *shape) {
            auto& n = result[offset++];
            if (n == 1) n = extent;
            else if (extent != n && extent != 1) throw ShapeError("incompatible broadcast dimensions");
        }
    }
    (void)element_count(result);
    return result;
}

Strides broadcast_strides(const Layout& source, const Shape& target) {
    const auto rank = source.shape.size();
    if (source.strides.size() != rank || rank > target.size()) throw ShapeError("invalid broadcast rank");
    Strides steps(target.size(), 0);
    for (std::size_t i = 0; i < rank; ++i) {
        const auto j = target.size() - rank + i;
        if (source.shape[i] == 1) continue;
        if (source.shape[i] != target[j]) throw ShapeError("incompatible broadcast dimension");
        steps[j] = source.strides[i];
    }
    return steps;
}

}  // namespace radix
