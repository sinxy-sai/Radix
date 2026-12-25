#pragma once

#include "backend/operations.hpp"

namespace radix::backend::avx2 {

template<Real T>
std::size_t arithmetic_prefix(Op op, VectorView<T> a, VectorView<T> b, std::span<T> out) noexcept;

template<Real T>
std::size_t remainder_prefix(VectorView<T> a, VectorView<T> b, std::span<T> out) noexcept;

}  // namespace radix::backend::avx2

namespace radix::backend::avx512 {
template<Real T>
std::size_t arithmetic_prefix(Op op, VectorView<T> a, VectorView<T> b, std::span<T> out) noexcept;
}  // namespace radix::backend::avx512
