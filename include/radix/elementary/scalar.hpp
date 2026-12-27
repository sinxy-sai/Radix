#pragma once

#include <radix/elementary/decompose.hpp>
#include <radix/elementary/detail/dispatch.hpp>
#include <radix/elementary/roots.hpp>

#include <utility>

namespace radix::elementary {

// Angles are in radians. Invalid real arguments return NaN.
template <Real T> [[nodiscard]] inline T exp(T x) noexcept {
    if constexpr (std::same_as<T, float>)
        return detail::dispatch_single<&detail::Functions::exp, detail::single::exp>(x);
    return static_cast<T>(detail::dispatch<&detail::Functions::exp, detail::native_exp>(x));
}
template <Real T> [[nodiscard]] inline T expm1(T x) noexcept {
    if constexpr (std::same_as<T, float>)
        return detail::dispatch_single<&detail::Functions::expm1, detail::single::expm1>(x);
    return static_cast<T>(detail::dispatch<&detail::Functions::expm1, detail::native_expm1>(x));
}
template <Real T> [[nodiscard]] inline T exp2(T x) noexcept {
    if constexpr (std::same_as<T, float>)
        return detail::dispatch_single<&detail::Functions::exp2, detail::single::exp2>(x);
    return static_cast<T>(detail::dispatch<&detail::Functions::exp2, detail::native_exp2>(x));
}
template <Real T> [[nodiscard]] inline T log(T x) noexcept {
    if constexpr (std::same_as<T, float>)
        return detail::dispatch_single<&detail::Functions::log, detail::single::log>(x);
    return static_cast<T>(detail::dispatch<&detail::Functions::log, detail::native_log>(x));
}
template <Real T> [[nodiscard]] inline T log1p(T x) noexcept {
    if constexpr (std::same_as<T, float>)
        return detail::dispatch_single<&detail::Functions::log1p, detail::single::log1p>(x);
    return static_cast<T>(detail::dispatch<&detail::Functions::log1p, detail::native_log1p>(x));
}
template <Real T> [[nodiscard]] inline T log2(T x) noexcept {
    if constexpr (std::same_as<T, float>)
        return detail::dispatch_single<&detail::Functions::log2, detail::single::log2>(x);
    return static_cast<T>(detail::dispatch<&detail::Functions::log2, detail::native_log2>(x));
}
template <Real T> [[nodiscard]] inline T log10(T x) noexcept {
    if constexpr (std::same_as<T, float>)
        return detail::dispatch_single<&detail::Functions::log10, detail::single::log10>(x);
    return static_cast<T>(detail::dispatch<&detail::Functions::log10, detail::native_log10>(x));
}
template <Real T> [[nodiscard]] inline T sin(T x) noexcept {
    if constexpr (std::same_as<T, float>)
        return detail::dispatch_single<&detail::Functions::sin, detail::single::sin>(x);
    return static_cast<T>(detail::dispatch<&detail::Functions::sin, detail::native_sin>(x));
}
template <Real T> [[nodiscard]] inline T cos(T x) noexcept {
    if constexpr (std::same_as<T, float>)
        return detail::dispatch_single<&detail::Functions::cos, detail::single::cos>(x);
    return static_cast<T>(detail::dispatch<&detail::Functions::cos, detail::native_cos>(x));
}
template <Real T> [[nodiscard]] inline T tan(T x) noexcept {
    if constexpr (std::same_as<T, float>)
        return detail::dispatch_single<&detail::Functions::tan, detail::single::tan>(x);
    return static_cast<T>(detail::dispatch<&detail::Functions::tan, detail::native_tan>(x));
}
template <Real T> [[nodiscard]] inline T asin(T x) noexcept {
    if constexpr (std::same_as<T, float>)
        return detail::dispatch_single<&detail::Functions::asin, detail::single::asin>(x);
    return static_cast<T>(detail::dispatch<&detail::Functions::asin, detail::native_asin>(x));
}
template <Real T> [[nodiscard]] inline T acos(T x) noexcept {
    if constexpr (std::same_as<T, float>)
        return detail::dispatch_single<&detail::Functions::acos, detail::single::acos>(x);
    return static_cast<T>(detail::dispatch<&detail::Functions::acos, detail::native_acos>(x));
}
template <Real T> [[nodiscard]] inline T atan(T x) noexcept {
    if constexpr (std::same_as<T, float>)
        return detail::dispatch_single<&detail::Functions::atan, detail::single::atan>(x);
    return static_cast<T>(detail::dispatch<&detail::Functions::atan, detail::native_atan>(x));
}

template <Real T> [[nodiscard]] inline T pow(T x, T y) noexcept {
    if constexpr (std::same_as<T, float>)
        return detail::dispatch_single<&detail::Functions::pow, detail::single::pow>(x, y);
    return static_cast<T>(detail::functions().pow(x, y));
}
template <Real T> [[nodiscard]] inline T atan2(T y, T x) noexcept {
    if constexpr (std::same_as<T, float>)
        return detail::dispatch_single<&detail::Functions::atan2, detail::single::atan2>(y, x);
    return static_cast<T>(detail::functions().atan2(y, x));
}

template <Real T> [[nodiscard]] std::pair<T, T> sincos(T x) noexcept {
    if constexpr (std::same_as<T, double>)
        if (&detail::functions() == &detail::native) return detail::native_sincos(x);
    return {elementary::sin(x), elementary::cos(x)};
}

template <Real T> [[nodiscard]] T sinpi(T x) noexcept;
template <Real T> [[nodiscard]] T cospi(T x) noexcept;
template <Real T> [[nodiscard]] T sinh(T x) noexcept;
template <Real T> [[nodiscard]] T cosh(T x) noexcept;
template <Real T> [[nodiscard]] T tanh(T x) noexcept;
template <Real T> [[nodiscard]] T asinh(T x) noexcept;
template <Real T> [[nodiscard]] T acosh(T x) noexcept;
template <Real T> [[nodiscard]] T atanh(T x) noexcept;

} // namespace radix::elementary
