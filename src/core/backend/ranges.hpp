#pragma once

#include <radix/core/buffer.hpp>

namespace radix::backend {

inline std::size_t broadcast_size(std::size_t x, std::size_t y) {
    if (x != y && x != 1 && y != 1) throw ShapeError("incompatible elementwise input lengths");
    return x == 1 ? y : x;
}

template <Scalar T> bool alias(VectorView<T> x, std::span<T> out) {
    if (x.empty() || out.empty()) return false;
    if (x.data() == out.data() && x.size() == out.size()) return true;
    if (memory::overlaps(x, out)) throw ShapeError("partially overlapping elementwise output");
    return false;
}

} // namespace radix::backend
