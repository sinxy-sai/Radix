#include <radix/elementary.hpp>
#include "backend/scalar/elementwise.hpp"
#include "scalar_math.hpp"

namespace radix::elementary {

constinit const detail::Functions detail::portable = detail::kernels<backend::math::Portable>();

template<Real T> T sin(T x) noexcept { return static_cast<T>(detail::functions().sin(x)); }
template<Real T> T cos(T x) noexcept { return static_cast<T>(detail::functions().cos(x)); }
template<Real T> T tan(T x) noexcept { return static_cast<T>(detail::functions().tan(x)); }
template<Real T> T asin(T x) noexcept { return static_cast<T>(detail::functions().asin(x)); }
template<Real T> T acos(T x) noexcept { return static_cast<T>(detail::functions().acos(x)); }
template<Real T> T atan(T x) noexcept { return static_cast<T>(detail::functions().atan(x)); }
template<Real T> T atan2(T y, T x) noexcept { return static_cast<T>(detail::functions().atan2(y, x)); }

RADIX_SIMD_UNARY(sin);
RADIX_SIMD_UNARY(cos);
RADIX_SIMD_UNARY(tan);
RADIX_SIMD_UNARY(asin);
RADIX_SIMD_UNARY(acos);
RADIX_SIMD_UNARY(atan);
RADIX_SIMD_BINARY(atan2);

}  // namespace radix::elementary
