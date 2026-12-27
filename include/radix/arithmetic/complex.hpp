#pragma once

#include <radix/core/buffer.hpp>
#include <utility>

namespace radix::arithmetic {

// Complex scalar and contiguous vector overloads. Binary functions
// broadcast a length-one input. A component result cannot alias its input.
template <ComplexScalar T> [[nodiscard]] T negate(T x) noexcept;
template <ComplexScalar T> [[nodiscard]] Buffer<T> negate(VectorView<T> x);
template <ComplexScalar T> void negate_into(VectorView<T> x, std::span<T> out);

template <ComplexScalar T> [[nodiscard]] T conj(T x) noexcept;
template <ComplexScalar T> [[nodiscard]] Buffer<T> conj(VectorView<T> x);
template <ComplexScalar T> void conj_into(VectorView<T> x, std::span<T> out);

template <ComplexScalar T> [[nodiscard]] T add(T x, T y) noexcept;
template <ComplexScalar T> [[nodiscard]] Buffer<T> add(VectorView<T> x, VectorView<T> y);
template <ComplexScalar T> void add_into(VectorView<T> x, VectorView<T> y, std::span<T> out);

template <ComplexScalar T> [[nodiscard]] T subtract(T x, T y) noexcept;
template <ComplexScalar T> [[nodiscard]] Buffer<T> subtract(VectorView<T> x, VectorView<T> y);
template <ComplexScalar T> void subtract_into(VectorView<T> x, VectorView<T> y, std::span<T> out);

template <ComplexScalar T> [[nodiscard]] T multiply(T x, T y) noexcept;
template <ComplexScalar T> [[nodiscard]] Buffer<T> multiply(VectorView<T> x, VectorView<T> y);
template <ComplexScalar T> void multiply_into(VectorView<T> x, VectorView<T> y, std::span<T> out);

template <ComplexScalar T> [[nodiscard]] T divide(T x, T y) noexcept;
template <ComplexScalar T> [[nodiscard]] Buffer<T> divide(VectorView<T> x, VectorView<T> y);
template <ComplexScalar T> void divide_into(VectorView<T> x, VectorView<T> y, std::span<T> out);

template <ComplexScalar T> [[nodiscard]] typename T::value_type real(T x) noexcept;
template <ComplexScalar T> [[nodiscard]] Buffer<typename T::value_type> real(VectorView<T> x);
template <ComplexScalar T> void real_into(VectorView<T> x, std::span<typename T::value_type> out);

template <ComplexScalar T> [[nodiscard]] typename T::value_type imag(T x) noexcept;
template <ComplexScalar T> [[nodiscard]] Buffer<typename T::value_type> imag(VectorView<T> x);
template <ComplexScalar T> void imag_into(VectorView<T> x, std::span<typename T::value_type> out);

} // namespace radix::arithmetic
