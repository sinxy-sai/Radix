#pragma once

#include "backend/dispatch.hpp"

namespace radix::backend::avx2 {

template<Real T>
std::size_t arithmetic_prefix(Op op, VectorView<T> a, VectorView<T> b, std::span<T> out) noexcept;

}  // namespace radix::backend::avx2
