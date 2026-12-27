#pragma once

#include <radix/core/iterator.hpp>

namespace radix::detail {

// A prevalidated innermost axis. data addresses logical element zero,
// step is signed and measured in elements. Only inputs may broadcast.
template <class T> struct Line {
    T* data;
    std::ptrdiff_t step;

    T* at(std::size_t i) const noexcept { return data + static_cast<std::ptrdiff_t>(i) * step; }
};

template <Real T> using DirectLine = bool (*)(std::size_t, std::size_t, Line<T>, const Line<const T>*);

// Used by native buffer adapters after checking shape, bounds and aliasing.
// Shares the same gather, scatter and broadcast rules as IterationPlan.
template <Real T>
void map_line(std::size_t width, Line<T> output, std::span<const Line<const T>> inputs, BlockKernel<T> kernel,
              const void* fn, DirectLine<T> direct);

} // namespace radix::detail
