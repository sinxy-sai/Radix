#pragma once

#include <radix/core/backend.hpp>
#include <radix/core/types.hpp>

namespace radix::backend::arm {
template<Real T>
std::size_t neon(Op, VectorView<T>, VectorView<T>, VectorView<T>, std::span<T>) noexcept;
template<Real T>
std::size_t sve(Op, VectorView<T>, VectorView<T>, VectorView<T>, std::span<T>) noexcept;
}  // namespace radix::backend::arm
