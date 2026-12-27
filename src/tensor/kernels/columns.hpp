#pragma once

#include <radix/core/reduction.hpp>

namespace radix::tensor::detail {

// Independent reductions at consecutive output positions. Consume a
// whole number of SIMD vectors, returning the first unprocessed column.
template <Real T> struct Columns {
    const T* data;
    T* out;
    std::ptrdiff_t stride;
    std::size_t depth, width;
};

template <Real T> std::size_t columns256(Columns<T>, Reduction);
template <Real T> std::size_t columns512(Columns<T>, Reduction);

} // namespace radix::tensor::detail
