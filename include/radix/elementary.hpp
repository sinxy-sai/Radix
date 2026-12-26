#pragma once

#include <radix/elementary/extended.hpp>

#include <radix/core/buffer.hpp>
#include <radix/elementary/dispatch.hpp>
#if defined(__x86_64__) || defined(_M_X64)
#include <emmintrin.h>
#endif

namespace radix::elementary {

// *_into requires the exact result length. Full in-place operation is
// supported. Partially overlapping input and output spans are rejected.

// Angles are in radians. Invalid real arguments return NaN.
#if defined(__x86_64__) || defined(_M_X64)
// SSE2 is part of the x86-64 baseline. Round directly in the input
// format without a runtime dispatch or an extra function call.
template<Real T> [[nodiscard]] inline T sqrt(T x) noexcept {
    if constexpr (std::same_as<T, float>)
        return _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(x)));
    else
        return _mm_cvtsd_f64(_mm_sqrt_sd(_mm_setzero_pd(), _mm_set_sd(x)));
}
#else
template<Real T> [[nodiscard]] T sqrt(T x) noexcept;
#endif
template<Real T> [[nodiscard]] Buffer<T> sqrt(VectorView<T> x);
template<Real T> void sqrt_into(VectorView<T> x, std::span<T> out);
template<Real T> [[nodiscard]] inline T exp(T x) noexcept {
    if constexpr (std::same_as<T, float>)
        return detail::dispatch_single<&detail::Functions::exp, detail::single::exp>(x);
    return static_cast<T>(detail::dispatch<&detail::Functions::exp, detail::native_exp>(x));
}
template<Real T> [[nodiscard]] Buffer<T> exp(VectorView<T> x);
template<Real T> void exp_into(VectorView<T> x, std::span<T> out);
template<Real T> [[nodiscard]] inline T expm1(T x) noexcept {
    if constexpr (std::same_as<T, float>)
        return detail::dispatch_single<&detail::Functions::expm1, detail::single::expm1>(x);
    return static_cast<T>(detail::dispatch<&detail::Functions::expm1, detail::native_expm1>(x));
}
template<Real T> [[nodiscard]] Buffer<T> expm1(VectorView<T> x);
template<Real T> void expm1_into(VectorView<T> x, std::span<T> out);
template<Real T> [[nodiscard]] inline T exp2(T x) noexcept {
    if constexpr (std::same_as<T, float>)
        return detail::dispatch_single<&detail::Functions::exp2, detail::single::exp2>(x);
    return static_cast<T>(detail::dispatch<&detail::Functions::exp2, detail::native_exp2>(x));
}
template<Real T> [[nodiscard]] Buffer<T> exp2(VectorView<T> x);
template<Real T> void exp2_into(VectorView<T> x, std::span<T> out);
template<Real T> [[nodiscard]] inline T log(T x) noexcept {
    if constexpr (std::same_as<T, float>)
        return detail::dispatch_single<&detail::Functions::log, detail::single::log>(x);
    return static_cast<T>(detail::dispatch<&detail::Functions::log, detail::native_log>(x));
}
template<Real T> [[nodiscard]] Buffer<T> log(VectorView<T> x);
template<Real T> void log_into(VectorView<T> x, std::span<T> out);
template<Real T> [[nodiscard]] inline T log1p(T x) noexcept {
    if constexpr (std::same_as<T, float>)
        return detail::dispatch_single<&detail::Functions::log1p, detail::single::log1p>(x);
    return static_cast<T>(detail::dispatch<&detail::Functions::log1p, detail::native_log1p>(x));
}
template<Real T> [[nodiscard]] Buffer<T> log1p(VectorView<T> x);
template<Real T> void log1p_into(VectorView<T> x, std::span<T> out);
template<Real T> [[nodiscard]] inline T log2(T x) noexcept {
    if constexpr (std::same_as<T, float>)
        return detail::dispatch_single<&detail::Functions::log2, detail::single::log2>(x);
    return static_cast<T>(detail::dispatch<&detail::Functions::log2, detail::native_log2>(x));
}
template<Real T> [[nodiscard]] Buffer<T> log2(VectorView<T> x);
template<Real T> void log2_into(VectorView<T> x, std::span<T> out);
template<Real T> [[nodiscard]] inline T log10(T x) noexcept {
    if constexpr (std::same_as<T, float>)
        return detail::dispatch_single<&detail::Functions::log10, detail::single::log10>(x);
    return static_cast<T>(detail::dispatch<&detail::Functions::log10, detail::native_log10>(x));
}
template<Real T> [[nodiscard]] Buffer<T> log10(VectorView<T> x);
template<Real T> void log10_into(VectorView<T> x, std::span<T> out);
template<Real T> [[nodiscard]] inline T sin(T x) noexcept {
    if constexpr (std::same_as<T, float>)
        return detail::dispatch_single<&detail::Functions::sin, detail::single::sin>(x);
    return static_cast<T>(detail::dispatch<&detail::Functions::sin, detail::native_sin>(x));
}
template<Real T> [[nodiscard]] Buffer<T> sin(VectorView<T> x);
template<Real T> void sin_into(VectorView<T> x, std::span<T> out);
template<Real T> [[nodiscard]] inline T cos(T x) noexcept {
    if constexpr (std::same_as<T, float>)
        return detail::dispatch_single<&detail::Functions::cos, detail::single::cos>(x);
    return static_cast<T>(detail::dispatch<&detail::Functions::cos, detail::native_cos>(x));
}
template<Real T> [[nodiscard]] Buffer<T> cos(VectorView<T> x);
template<Real T> void cos_into(VectorView<T> x, std::span<T> out);
template<Real T> [[nodiscard]] inline T tan(T x) noexcept {
    if constexpr (std::same_as<T, float>)
        return detail::dispatch_single<&detail::Functions::tan, detail::single::tan>(x);
    return static_cast<T>(detail::dispatch<&detail::Functions::tan, detail::native_tan>(x));
}
template<Real T> [[nodiscard]] Buffer<T> tan(VectorView<T> x);
template<Real T> void tan_into(VectorView<T> x, std::span<T> out);
template<Real T> [[nodiscard]] inline T asin(T x) noexcept {
    if constexpr (std::same_as<T, float>)
        return detail::dispatch_single<&detail::Functions::asin, detail::single::asin>(x);
    return static_cast<T>(detail::dispatch<&detail::Functions::asin, detail::native_asin>(x));
}
template<Real T> [[nodiscard]] Buffer<T> asin(VectorView<T> x);
template<Real T> void asin_into(VectorView<T> x, std::span<T> out);
template<Real T> [[nodiscard]] inline T acos(T x) noexcept {
    if constexpr (std::same_as<T, float>)
        return detail::dispatch_single<&detail::Functions::acos, detail::single::acos>(x);
    return static_cast<T>(detail::dispatch<&detail::Functions::acos, detail::native_acos>(x));
}
template<Real T> [[nodiscard]] Buffer<T> acos(VectorView<T> x);
template<Real T> void acos_into(VectorView<T> x, std::span<T> out);
template<Real T> [[nodiscard]] inline T atan(T x) noexcept {
    if constexpr (std::same_as<T, float>)
        return detail::dispatch_single<&detail::Functions::atan, detail::single::atan>(x);
    return static_cast<T>(detail::dispatch<&detail::Functions::atan, detail::native_atan>(x));
}
template<Real T> [[nodiscard]] Buffer<T> atan(VectorView<T> x);
template<Real T> void atan_into(VectorView<T> x, std::span<T> out);

// Binary views must have equal lengths or one input of length one.
template<Real T> [[nodiscard]] inline T pow(T x, T y) noexcept {
    if constexpr (std::same_as<T, float>)
        return detail::dispatch_single<&detail::Functions::pow, detail::single::pow>(x, y);
    return static_cast<T>(detail::functions().pow(x, y));
}
template<Real T> [[nodiscard]] Buffer<T> pow(VectorView<T> x, VectorView<T> y);
template<Real T> void pow_into(VectorView<T> x, VectorView<T> y, std::span<T> out);
template<Real T> [[nodiscard]] inline T atan2(T y, T x) noexcept {
    if constexpr (std::same_as<T, float>)
        return detail::dispatch_single<&detail::Functions::atan2, detail::single::atan2>(y, x);
    return static_cast<T>(detail::functions().atan2(y, x));
}
template<Real T> [[nodiscard]] Buffer<T> atan2(VectorView<T> y, VectorView<T> x);
template<Real T> void atan2_into(VectorView<T> y, VectorView<T> x, std::span<T> out);

template<Real T> std::pair<T,T> sincos(T x) {
    return {elementary::sin<T>(x),elementary::cos<T>(x)};
}

}  // namespace radix::elementary
