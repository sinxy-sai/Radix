#pragma once

#include "core/backend/operations.hpp"

namespace radix::arithmetic::detail {

// Byte access works for both Radix masks and NumPy bool storage. Reading
// a noncanonical nonzero byte as a C++ bool would be undefined behavior.
using MaskInput = std::span<const std::byte>;
using MaskOutput = std::span<std::byte>;

template <Scalar T> void compare(backend::Op, VectorView<T>, VectorView<T>, MaskOutput);
void logical(backend::Op, MaskInput, MaskInput, MaskOutput);
template <Scalar T> void select(MaskInput, VectorView<T>, VectorView<T>, std::span<T>);

#ifdef RADIX_HAS_AVX2
template <Real T> std::size_t compare256(backend::Op, VectorView<T>, VectorView<T>, MaskOutput) noexcept;
std::size_t logical256(backend::Op, MaskInput, MaskInput, MaskOutput) noexcept;
template <Real T> std::size_t select256(MaskInput, VectorView<T>, VectorView<T>, std::span<T>) noexcept;
#endif
#ifdef RADIX_HAS_AVX512
template <Real T> std::size_t compare512(backend::Op, VectorView<T>, VectorView<T>, MaskOutput) noexcept;
template <Real T> std::size_t select512(MaskInput, VectorView<T>, VectorView<T>, std::span<T>) noexcept;
#endif

} // namespace radix::arithmetic::detail
