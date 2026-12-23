#include <radix/elementary.hpp>
#include "backend/scalar/elementwise.hpp"
#include "functions.hpp"

namespace radix::elementary {

template<Real T> T exp(T x) noexcept { return static_cast<T>(detail::functions().exp(x)); }
template<Real T> T exp2(T x) noexcept { return static_cast<T>(detail::functions().exp2(x)); }
template<Real T> T expm1(T x) noexcept { return static_cast<T>(detail::functions().expm1(x)); }

template<Real T> T log(T x) noexcept { return static_cast<T>(detail::functions().log(x)); }
template<Real T> T log1p(T x) noexcept { return static_cast<T>(detail::functions().log1p(x)); }
template<Real T> T log2(T x) noexcept { return static_cast<T>(detail::functions().log2(x)); }
template<Real T> T log10(T x) noexcept { return static_cast<T>(detail::functions().log10(x)); }
template<Real T> T pow(T x, T y) noexcept { return static_cast<T>(detail::functions().pow(x, y)); }

RADIX_SIMD_UNARY(exp);
RADIX_SIMD_UNARY(expm1);
RADIX_SIMD_UNARY(exp2);
RADIX_SIMD_UNARY(log);
RADIX_SIMD_UNARY(log1p);
RADIX_SIMD_UNARY(log2);
RADIX_SIMD_UNARY(log10);
RADIX_SIMD_BINARY(pow);

}  // namespace radix::elementary
