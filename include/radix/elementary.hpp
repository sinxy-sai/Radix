#pragma once

#include <radix/core/buffer.hpp>

namespace radix::elementary {

// Angles are in radians. Invalid real arguments return NaN.
template<Real T> [[nodiscard]] T sqrt(T x) noexcept;
template<Real T> [[nodiscard]] Buffer<T> sqrt(VectorView<T> x);
template<Real T> [[nodiscard]] T exp(T x) noexcept;
template<Real T> [[nodiscard]] Buffer<T> exp(VectorView<T> x);
template<Real T> [[nodiscard]] T expm1(T x) noexcept;
template<Real T> [[nodiscard]] Buffer<T> expm1(VectorView<T> x);
template<Real T> [[nodiscard]] T exp2(T x) noexcept;
template<Real T> [[nodiscard]] Buffer<T> exp2(VectorView<T> x);
template<Real T> [[nodiscard]] T log(T x) noexcept;
template<Real T> [[nodiscard]] Buffer<T> log(VectorView<T> x);
template<Real T> [[nodiscard]] T log1p(T x) noexcept;
template<Real T> [[nodiscard]] Buffer<T> log1p(VectorView<T> x);
template<Real T> [[nodiscard]] T log2(T x) noexcept;
template<Real T> [[nodiscard]] Buffer<T> log2(VectorView<T> x);
template<Real T> [[nodiscard]] T log10(T x) noexcept;
template<Real T> [[nodiscard]] Buffer<T> log10(VectorView<T> x);
template<Real T> [[nodiscard]] T sin(T x) noexcept;
template<Real T> [[nodiscard]] Buffer<T> sin(VectorView<T> x);
template<Real T> [[nodiscard]] T cos(T x) noexcept;
template<Real T> [[nodiscard]] Buffer<T> cos(VectorView<T> x);
template<Real T> [[nodiscard]] T tan(T x) noexcept;
template<Real T> [[nodiscard]] Buffer<T> tan(VectorView<T> x);
template<Real T> [[nodiscard]] T asin(T x) noexcept;
template<Real T> [[nodiscard]] Buffer<T> asin(VectorView<T> x);
template<Real T> [[nodiscard]] T acos(T x) noexcept;
template<Real T> [[nodiscard]] Buffer<T> acos(VectorView<T> x);
template<Real T> [[nodiscard]] T atan(T x) noexcept;
template<Real T> [[nodiscard]] Buffer<T> atan(VectorView<T> x);

// Binary views must have equal lengths or one input of length one.
template<Real T> [[nodiscard]] T pow(T x, T y) noexcept;
template<Real T> [[nodiscard]] Buffer<T> pow(VectorView<T> x, VectorView<T> y);
template<Real T> [[nodiscard]] T atan2(T y, T x) noexcept;
template<Real T> [[nodiscard]] Buffer<T> atan2(VectorView<T> y, VectorView<T> x);

}  // namespace radix::elementary
