#pragma once

#include "core/backend/elementwise.hpp"
#include "kernels/dispatch.hpp"

namespace radix::elementary::detail {

using backend::Op;

template<Op Kernel, Real T, class... Args>
Buffer<T> map(VectorView<T> x, Args... args) {
    return backend::map<Kernel, backend::prefix<T, true>>(x, args...);
}

template<Op Kernel, Real T, class... Args>
void map_into(VectorView<T> x, Args... args) {
    backend::map_into<Kernel, backend::prefix<T, true>>(x, args...);
}

}  // namespace radix::elementary::detail
