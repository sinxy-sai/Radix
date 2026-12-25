#pragma once

#include <radix/core/buffer.hpp>
#include <radix/elementary/dispatch.hpp>

namespace radix::elementary {

// Angles are in radians. Invalid real arguments return NaN.
template<Real T> [[nodiscard]] T sqrt(T x) noexcept;
template<Real T> [[nodiscard]] Buffer<T> sqrt(VectorView<T> x);
template<Real T> [[nodiscard]] inline T exp(T x) noexcept {
    return static_cast<T>(detail::dispatch<&detail::Functions::exp, detail::native_exp>(x));
}
template<Real T> [[nodiscard]] Buffer<T> exp(VectorView<T> x);
template<Real T> [[nodiscard]] inline T expm1(T x) noexcept {
    if constexpr (std::same_as<T, float>)
        return detail::dispatch_single<&detail::Functions::expm1, detail::single::expm1>(x);
    return static_cast<T>(detail::functions().expm1(x));
}
template<Real T> [[nodiscard]] Buffer<T> expm1(VectorView<T> x);
template<Real T> [[nodiscard]] inline T exp2(T x) noexcept {
    if constexpr (std::same_as<T, float>)
        return detail::dispatch_single<&detail::Functions::exp2, detail::single::exp2>(x);
    return static_cast<T>(detail::functions().exp2(x));
}
template<Real T> [[nodiscard]] Buffer<T> exp2(VectorView<T> x);
template<Real T> [[nodiscard]] inline T log(T x) noexcept {
    return static_cast<T>(detail::dispatch<&detail::Functions::log, detail::native_log>(x));
}
template<Real T> [[nodiscard]] Buffer<T> log(VectorView<T> x);
template<Real T> [[nodiscard]] inline T log1p(T x) noexcept {
    if constexpr (std::same_as<T, float>)
        return detail::dispatch_single<&detail::Functions::log1p, detail::single::log1p>(x);
    return static_cast<T>(detail::functions().log1p(x));
}
template<Real T> [[nodiscard]] Buffer<T> log1p(VectorView<T> x);
template<Real T> [[nodiscard]] inline T log2(T x) noexcept {
    if constexpr (std::same_as<T, float>)
        return detail::dispatch_single<&detail::Functions::log2, detail::single::log2>(x);
    return static_cast<T>(detail::functions().log2(x));
}
template<Real T> [[nodiscard]] Buffer<T> log2(VectorView<T> x);
template<Real T> [[nodiscard]] inline T log10(T x) noexcept {
    return static_cast<T>(detail::dispatch<&detail::Functions::log10, detail::native_log10>(x));
}
template<Real T> [[nodiscard]] Buffer<T> log10(VectorView<T> x);
template<Real T> [[nodiscard]] inline T sin(T x) noexcept {
    if constexpr (std::same_as<T, float>)
        return detail::dispatch_single<&detail::Functions::sin, detail::single::sin>(x);
    return static_cast<T>(detail::functions().sin(x));
}
template<Real T> [[nodiscard]] Buffer<T> sin(VectorView<T> x);
template<Real T> [[nodiscard]] inline T cos(T x) noexcept {
    if constexpr (std::same_as<T, float>)
        return detail::dispatch_single<&detail::Functions::cos, detail::single::cos>(x);
    return static_cast<T>(detail::functions().cos(x));
}
template<Real T> [[nodiscard]] Buffer<T> cos(VectorView<T> x);
template<Real T> [[nodiscard]] inline T tan(T x) noexcept {
    if constexpr (std::same_as<T, float>)
        return detail::dispatch_single<&detail::Functions::tan, detail::single::tan>(x);
    return static_cast<T>(detail::functions().tan(x));
}
template<Real T> [[nodiscard]] Buffer<T> tan(VectorView<T> x);
template<Real T> [[nodiscard]] inline T asin(T x) noexcept {
    if constexpr (std::same_as<T, float>)
        return detail::dispatch_single<&detail::Functions::asin, detail::single::asin>(x);
    return static_cast<T>(detail::functions().asin(x));
}
template<Real T> [[nodiscard]] Buffer<T> asin(VectorView<T> x);
template<Real T> [[nodiscard]] inline T acos(T x) noexcept {
    if constexpr (std::same_as<T, float>)
        return detail::dispatch_single<&detail::Functions::acos, detail::single::acos>(x);
    return static_cast<T>(detail::functions().acos(x));
}
template<Real T> [[nodiscard]] Buffer<T> acos(VectorView<T> x);
template<Real T> [[nodiscard]] inline T atan(T x) noexcept {
    if constexpr (std::same_as<T, float>)
        return detail::dispatch_single<&detail::Functions::atan, detail::single::atan>(x);
    return static_cast<T>(detail::functions().atan(x));
}
template<Real T> [[nodiscard]] Buffer<T> atan(VectorView<T> x);

// Binary views must have equal lengths or one input of length one.
template<Real T> [[nodiscard]] inline T pow(T x, T y) noexcept {
    if constexpr (std::same_as<T, float>)
        return detail::dispatch_single<&detail::Functions::pow, detail::single::pow>(x, y);
    return static_cast<T>(detail::functions().pow(x, y));
}
template<Real T> [[nodiscard]] Buffer<T> pow(VectorView<T> x, VectorView<T> y);
template<Real T> [[nodiscard]] inline T atan2(T y, T x) noexcept {
    if constexpr (std::same_as<T, float>)
        return detail::dispatch_single<&detail::Functions::atan2, detail::single::atan2>(y, x);
    return static_cast<T>(detail::functions().atan2(y, x));
}
template<Real T> [[nodiscard]] Buffer<T> atan2(VectorView<T> y, VectorView<T> x);

}  // namespace radix::elementary
