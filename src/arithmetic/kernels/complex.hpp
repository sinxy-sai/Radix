#pragma once

#include <radix/core/types.hpp>
#include <radix/core/backend.hpp>

namespace radix::arithmetic::detail {

#ifdef RADIX_HAS_FMA
template <backend::Op Op, ComplexScalar T>
std::size_t precise256(VectorView<T> a, VectorView<T> b, std::span<T> out, std::size_t first,
                       std::size_t count) noexcept;
#endif

#ifdef RADIX_HAS_AVX512
template <backend::Op Op, ComplexScalar T>
std::size_t precise512(VectorView<T> a, VectorView<T> b, std::span<T> out, std::size_t first,
                       std::size_t count) noexcept;

template <backend::Op Op, ComplexScalar T>
std::size_t binary512(VectorView<T> x, VectorView<T> y, std::span<T> out) noexcept;
#endif

#ifdef RADIX_HAS_AVX2
template <ComplexScalar T> std::size_t conjugate256(const T* x, T* out, std::size_t n) noexcept;
template <backend::Op Op, ComplexScalar T>
std::size_t binary256(VectorView<T> x, VectorView<T> y, std::span<T> out) noexcept;
template <ComplexScalar T>
std::size_t extract256(const T* x, typename T::value_type* out, std::size_t n, bool imaginary) noexcept;
#endif

} // namespace radix::arithmetic::detail
