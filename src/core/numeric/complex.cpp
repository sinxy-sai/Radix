#include <radix/core/traits.hpp>
#include <bit>
#include <limits>
#include "complex.hpp"
#include "core/backend/simd/features.hpp"
#include "exact.hpp"
#if defined(RADIX_HAS_AVX2) && (defined(_M_X64) || defined(__SSE2__))
#include <emmintrin.h>
#define RADIX_COMPLEX_PAIR 1
#endif

namespace radix::detail {
namespace {

// In the binary32 normal range a midpoint has exactly the low
// 29 bits 100...0 in binary64. A product sum is rounded just once.
// A quotient also incurs the denominator sum and reciprocal errors.
template <unsigned Guard> inline bool narrow(double x) noexcept {
    constexpr auto floor = std::bit_cast<std::uint64_t>(0x1p-126);
    constexpr auto ceiling = std::bit_cast<std::uint64_t>(0x1p556);
    constexpr auto half = 1u << 28;
    const auto bits = std::bit_cast<std::uint64_t>(std::abs(x));
    return !bits || (bits - floor < ceiling - floor &&
                     ((unsigned(bits) - (half - Guard)) & (2 * half - 1)) > 2 * Guard);
}

#ifdef RADIX_COMPLEX_PAIR
// Both components of a binary32 scalar fit in one SSE2 register
// after widening. Test both candidates before a single narrowing.
template <bool Divide>
RADIX_KERNEL_INLINE Complex<float> scalar_pair(Complex<float> x, Complex<float> y) noexcept {
    const auto load = [](Complex<float> v) {
        const auto bits = std::bit_cast<std::int64_t>(v);
        return _mm_cvtps_pd(_mm_castsi128_ps(_mm_cvtsi64_si128(bits)));
    };
    const auto a = load(x), b = load(y);
    const auto u = _mm_unpacklo_pd(a, a), v = _mm_unpackhi_pd(a, a);
    const auto w = _mm_shuffle_pd(b, b, 1);
    __m128d value;
    if constexpr (Divide) {
        const auto den = _mm_mul_pd(b, b);
        const auto sum = _mm_add_pd(den, _mm_shuffle_pd(den, den, 1));
        const auto r = _mm_mul_pd(u, _mm_xor_pd(b, _mm_set_pd(-0., 0.)));
        value = _mm_div_pd(_mm_add_pd(r, _mm_mul_pd(v, w)), sum);
    } else {
        const auto i = _mm_mul_pd(v, _mm_xor_pd(w, _mm_set_pd(0., -0.)));
        value = _mm_add_pd(_mm_mul_pd(u, b), i);
    }
    const auto mag = _mm_andnot_pd(_mm_set1_pd(-0.), value);
    // The low word marks ambiguous mantissas. The high word tests
    // 0 < |x| < 2^-126. The smallest nonzero magnitude is >= 2^-556.
    constexpr int guard = Divide ? 32 : 0;
    constexpr int first = int(std::bit_cast<std::uint64_t>(0x1p-126) >> 32) - 1;
    const auto delta = _mm_set_epi32(1, (1 << 28) - guard, 1, (1 << 28) - guard);
    const auto mask = _mm_set_epi32(0x7fffffff, (1 << 29) - 1, 0x7fffffff, (1 << 29) - 1);
    const auto bounds = _mm_set_epi32(first, 2 * guard + 1, first, 2 * guard + 1);
    const auto tail = _mm_and_si128(_mm_sub_epi32(_mm_castpd_si128(value), delta), mask);
    const auto bad = _mm_cmpgt_epi32(bounds, tail);
    if (!_mm_movemask_epi8(bad) && !_mm_movemask_pd(_mm_cmpnlt_pd(mag, _mm_set1_pd(0x1p556)))) {
        const auto packed = _mm_cvtsi128_si64(_mm_castps_si128(_mm_cvtpd_ps(value)));
        return std::bit_cast<Complex<float>>(packed);
    }
    if constexpr (Divide) return portable_divide(x, y);
    return portable_multiply(x, y);
}
#endif

struct ScalarOps {
    static double fma(double a, double b, double c) noexcept { return std::fma(a, b, c); }
    static double error(double x, double y, double z) noexcept { return std::fma(x, y, -z); }
    static double residual(double x, double y, double z) noexcept { return std::fma(-x, y, z); }
    static double abs(double a) noexcept { return std::abs(a); }
};

// An infinite component represents a direction. Contract the
// unbounded vector to signed unit and zero coordinates before a
// product, so an intermediate infinity times zero cannot erase
// a determinate component.
template <Real T> bool unbounded(Complex<T> z) noexcept {
    return std::isinf(z.real()) || std::isinf(z.imag());
}
template <Real T> Complex<T> direction(Complex<T> z, bool infinite) noexcept {
    const auto part = [infinite](T a) {
        if (infinite) return std::copysign(T(std::isinf(a)), a);
        return std::isnan(a) ? std::copysign(T{}, a) : a;
    };
    return {part(z.real()), part(z.imag())};
}

template <Real T> RADIX_COLD Complex<T> special_product(Complex<T> x, Complex<T> y) noexcept {
    const bool a = unbounded(x), b = unbounded(y);
    constexpr T infinity = std::numeric_limits<T>::infinity();
    constexpr T nan = std::numeric_limits<T>::quiet_NaN();
    if (!a && !b) return {nan, nan};
    x = direction(x, a);
    y = direction(y, b);
    return {infinity * (x.real() * y.real() - x.imag() * y.imag()),
            infinity * (x.real() * y.imag() + x.imag() * y.real())};
}

template <Real T> RADIX_COLD Complex<T> special_division(Complex<T> x, Complex<T> y) noexcept {
    if (y == Complex<T>{}) return {x.real() / y.real(), x.imag() / y.real()};
    if (unbounded(y) && is_finite(x.real()) && is_finite(x.imag())) {
        y = direction(y, true);
        return {std::copysign(T{}, x.real() * y.real() + x.imag() * y.imag()),
                std::copysign(T{}, x.imag() * y.real() - x.real() * y.imag())};
    }
    if (unbounded(x) && is_finite(y.real()) && is_finite(y.imag())) {
        constexpr T infinity = std::numeric_limits<T>::infinity();
        x = direction(x, true);
        return {infinity * (x.real() * y.real() + x.imag() * y.imag()),
                infinity * (x.imag() * y.real() - x.real() * y.imag())};
    }
    constexpr T nan = std::numeric_limits<T>::quiet_NaN();
    return {nan, nan};
}

template <Real T> RADIX_COLD Complex<T> exact_product(Complex<T> x, Complex<T> y) noexcept {
    return {numeric::rounded_pair(x.real(), y.real(), -x.imag(), y.imag()),
            numeric::rounded_pair(x.real(), y.imag(), x.imag(), y.real())};
}

} // namespace

template <Real T> Complex<T> portable_multiply(Complex<T> x, Complex<T> y) noexcept {
    const double a = x.real(), b = x.imag(), c = y.real(), d = y.imag();
    if constexpr (std::same_as<T, float>) {
        // Products are exact. A second rounding can only change the
        // result when their sum lands on a binary32 midpoint.
        const auto re = a * c - b * d, im = a * d + b * c;
        if (narrow<0>(re) && narrow<0>(im)) return {float(re), float(im)};
        if (!is_finite(re) || !is_finite(im)) return special_product(x, y);
        // An exact binary64 sum can be narrowed directly even on a
        // rounding midpoint or below the normal binary32 range.
        if (numeric::sum(a * c, -b * d).lo == 0 && numeric::sum(a * d, b * c).lo == 0)
            return {float(re), float(im)};
    } else {
        if (!is_finite(a) || !is_finite(b) || !is_finite(c) || !is_finite(d)) return special_product(x, y);
    }
    return exact_product(x, y);
}

template <Real T> Complex<T> complex_multiply(Complex<T> x, Complex<T> y) noexcept {
#ifdef RADIX_COMPLEX_PAIR
    if constexpr (std::same_as<T, float>)
        if (backend::use_avx2()) return scalar_pair<false>(x, y);
#endif
#ifdef RADIX_HAS_FMA
    if constexpr (std::same_as<T, double>)
        if (backend::use_fma()) return fused_multiply(x, y);
#endif
    return portable_multiply(x, y);
}

template <Real T> Complex<T> portable_divide(Complex<T> x, Complex<T> y) noexcept {
    const double a = x.real(), b = x.imag(), c = y.real(), d = y.imag();
    if constexpr (std::same_as<T, float>) {
        // Binary32 products are exact in binary64. Each nonzero
        // quotient is in [2^-556, 2^556] even at the endpoints.
        const auto inv = 1. / (c * c + d * d);
        const auto r = (a * c + b * d) * inv, i = (b * c - a * d) * inv;
        if (narrow<32>(r) && narrow<32>(i)) return {float(r), float(i)};
    }
    if (!is_finite(a) || !is_finite(b) || !is_finite(c) || !is_finite(d) || (!c && !d))
        return special_division(x, y);
    // The exact denominator is positive. Preserve signed-zero products
    // in the two numerators, independently of the platform's division algorithm.
    if (!d || !c) {
        const auto u = d ? x.imag() : x.real(), v = d ? -x.real() : x.imag();
        const auto divisor = d ? y.imag() : y.real();
        return {u ? u / divisor : T(a * c + b * d), v ? v / divisor : T(b * c - a * d)};
    }
    if (!a && !b) return {T(a * c + b * d), T(b * c - a * d)};
    if (x == y) return {T{1}, T{}};
    if constexpr (std::same_as<T, double>) {
        const auto ordinary = [](double t) {
            return !t || (std::abs(t) >= 0x1p-200 && std::abs(t) <= 0x1p200);
        };
        if (ordinary(a) && ordinary(b) && ordinary(c) && ordinary(d)) {
            const auto den = numeric::two_products<ScalarOps>(c, c, d, d);
            const auto inv = 1. / den.hi;
            const auto r =
                numeric::quotient_bounds<ScalarOps>(numeric::two_products<ScalarOps>(a, c, b, d), den, inv);
            const auto i =
                numeric::quotient_bounds<ScalarOps>(numeric::two_products<ScalarOps>(b, c, -a, d), den, inv);
            if (r.hi && i.hi && r.hi == r.lo && i.hi == i.lo) return {r.hi, i.hi};
        }
    }
    return numeric::rounded_division(x, y);
}

template <Real T> Complex<T> complex_divide(Complex<T> x, Complex<T> y) noexcept {
#ifdef RADIX_COMPLEX_PAIR
    if constexpr (std::same_as<T, float>)
        if (backend::use_avx2()) return scalar_pair<true>(x, y);
#endif
#ifdef RADIX_HAS_FMA
    if constexpr (std::same_as<T, double>)
        if (backend::use_fma()) return fused_divide(x, y);
#endif
    return portable_divide(x, y);
}

template Complex<float> portable_multiply(Complex<float>, Complex<float>) noexcept;
template Complex<double> portable_multiply(Complex<double>, Complex<double>) noexcept;
template Complex<float> complex_multiply(Complex<float>, Complex<float>) noexcept;
template Complex<double> complex_multiply(Complex<double>, Complex<double>) noexcept;
template Complex<float> portable_divide(Complex<float>, Complex<float>) noexcept;
template Complex<double> portable_divide(Complex<double>, Complex<double>) noexcept;
template Complex<float> complex_divide(Complex<float>, Complex<float>) noexcept;
template Complex<double> complex_divide(Complex<double>, Complex<double>) noexcept;

} // namespace radix::detail
