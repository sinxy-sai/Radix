#pragma once

#include <radix/core/buffer.hpp>
#include <utility>

namespace radix::elementary {

// Complex scalar and contiguous vector overloads. Binary functions
// broadcast a length-one input. A component result cannot alias its input.
template <ComplexScalar T> [[nodiscard]] T sqrt(T x) noexcept;
template <ComplexScalar T> [[nodiscard]] Buffer<T> sqrt(VectorView<T> x);
template <ComplexScalar T> void sqrt_into(VectorView<T> x, std::span<T> out);

template <ComplexScalar T> [[nodiscard]] T exp(T x) noexcept;
template <ComplexScalar T> [[nodiscard]] Buffer<T> exp(VectorView<T> x);
template <ComplexScalar T> void exp_into(VectorView<T> x, std::span<T> out);

template <ComplexScalar T> [[nodiscard]] T exp2(T x) noexcept;
template <ComplexScalar T> [[nodiscard]] Buffer<T> exp2(VectorView<T> x);
template <ComplexScalar T> void exp2_into(VectorView<T> x, std::span<T> out);

template <ComplexScalar T> [[nodiscard]] T expm1(T x) noexcept;
template <ComplexScalar T> [[nodiscard]] Buffer<T> expm1(VectorView<T> x);
template <ComplexScalar T> void expm1_into(VectorView<T> x, std::span<T> out);

template <ComplexScalar T> [[nodiscard]] T log(T x) noexcept;
template <ComplexScalar T> [[nodiscard]] Buffer<T> log(VectorView<T> x);
template <ComplexScalar T> void log_into(VectorView<T> x, std::span<T> out);

template <ComplexScalar T> [[nodiscard]] T log2(T x) noexcept;
template <ComplexScalar T> [[nodiscard]] Buffer<T> log2(VectorView<T> x);
template <ComplexScalar T> void log2_into(VectorView<T> x, std::span<T> out);

template <ComplexScalar T> [[nodiscard]] T log10(T x) noexcept;
template <ComplexScalar T> [[nodiscard]] Buffer<T> log10(VectorView<T> x);
template <ComplexScalar T> void log10_into(VectorView<T> x, std::span<T> out);

template <ComplexScalar T> [[nodiscard]] T log1p(T x) noexcept;
template <ComplexScalar T> [[nodiscard]] Buffer<T> log1p(VectorView<T> x);
template <ComplexScalar T> void log1p_into(VectorView<T> x, std::span<T> out);

template <ComplexScalar T> [[nodiscard]] T sin(T x) noexcept;
template <ComplexScalar T> [[nodiscard]] Buffer<T> sin(VectorView<T> x);
template <ComplexScalar T> void sin_into(VectorView<T> x, std::span<T> out);

template <ComplexScalar T> [[nodiscard]] T cos(T x) noexcept;
template <ComplexScalar T> [[nodiscard]] Buffer<T> cos(VectorView<T> x);
template <ComplexScalar T> void cos_into(VectorView<T> x, std::span<T> out);

template <ComplexScalar T> [[nodiscard]] T tan(T x) noexcept;
template <ComplexScalar T> [[nodiscard]] Buffer<T> tan(VectorView<T> x);
template <ComplexScalar T> void tan_into(VectorView<T> x, std::span<T> out);

template <ComplexScalar T> [[nodiscard]] T asin(T x) noexcept;
template <ComplexScalar T> [[nodiscard]] Buffer<T> asin(VectorView<T> x);
template <ComplexScalar T> void asin_into(VectorView<T> x, std::span<T> out);

template <ComplexScalar T> [[nodiscard]] T acos(T x) noexcept;
template <ComplexScalar T> [[nodiscard]] Buffer<T> acos(VectorView<T> x);
template <ComplexScalar T> void acos_into(VectorView<T> x, std::span<T> out);

template <ComplexScalar T> [[nodiscard]] T atan(T x) noexcept;
template <ComplexScalar T> [[nodiscard]] Buffer<T> atan(VectorView<T> x);
template <ComplexScalar T> void atan_into(VectorView<T> x, std::span<T> out);

template <ComplexScalar T> [[nodiscard]] T sinh(T x) noexcept;
template <ComplexScalar T> [[nodiscard]] Buffer<T> sinh(VectorView<T> x);
template <ComplexScalar T> void sinh_into(VectorView<T> x, std::span<T> out);

template <ComplexScalar T> [[nodiscard]] T cosh(T x) noexcept;
template <ComplexScalar T> [[nodiscard]] Buffer<T> cosh(VectorView<T> x);
template <ComplexScalar T> void cosh_into(VectorView<T> x, std::span<T> out);

template <ComplexScalar T> [[nodiscard]] T tanh(T x) noexcept;
template <ComplexScalar T> [[nodiscard]] Buffer<T> tanh(VectorView<T> x);
template <ComplexScalar T> void tanh_into(VectorView<T> x, std::span<T> out);

template <ComplexScalar T> [[nodiscard]] T asinh(T x) noexcept;
template <ComplexScalar T> [[nodiscard]] Buffer<T> asinh(VectorView<T> x);
template <ComplexScalar T> void asinh_into(VectorView<T> x, std::span<T> out);

template <ComplexScalar T> [[nodiscard]] T acosh(T x) noexcept;
template <ComplexScalar T> [[nodiscard]] Buffer<T> acosh(VectorView<T> x);
template <ComplexScalar T> void acosh_into(VectorView<T> x, std::span<T> out);

template <ComplexScalar T> [[nodiscard]] T atanh(T x) noexcept;
template <ComplexScalar T> [[nodiscard]] Buffer<T> atanh(VectorView<T> x);
template <ComplexScalar T> void atanh_into(VectorView<T> x, std::span<T> out);

template <ComplexScalar T> [[nodiscard]] T pow(T x, T y) noexcept;
template <ComplexScalar T> [[nodiscard]] Buffer<T> pow(VectorView<T> x, VectorView<T> y);
template <ComplexScalar T> void pow_into(VectorView<T> x, VectorView<T> y, std::span<T> out);

template <ComplexScalar T> [[nodiscard]] typename T::value_type magnitude(T x) noexcept;
template <ComplexScalar T> [[nodiscard]] Buffer<typename T::value_type> magnitude(VectorView<T> x);
template <ComplexScalar T> void magnitude_into(VectorView<T> x, std::span<typename T::value_type> out);

template <ComplexScalar T> [[nodiscard]] typename T::value_type angle(T x) noexcept;
template <ComplexScalar T> [[nodiscard]] Buffer<typename T::value_type> angle(VectorView<T> x);
template <ComplexScalar T> void angle_into(VectorView<T> x, std::span<typename T::value_type> out);

template <ComplexScalar T> [[nodiscard]] std::pair<T, T> sincos(T x) noexcept;
template <ComplexScalar T> [[nodiscard]] std::pair<Buffer<T>, Buffer<T>> sincos(VectorView<T> x);
template <ComplexScalar T> void sincos_into(VectorView<T> x, std::span<T> sine, std::span<T> cosine);

} // namespace radix::elementary
