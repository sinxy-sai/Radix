#pragma once

#include "real512.hpp"
#include <bit>

namespace radix::backend::avx512 {

struct D8 {
    __m512d v;
    D8() = default;
    D8(__m512d x) noexcept : v(x) {}
    D8(double x) noexcept : v(_mm512_set1_pd(x)) {}
    friend D8 operator+(const D8& x, const D8& y) noexcept { return _mm512_add_pd(x.v, y.v); }
    friend D8 operator-(const D8& x, const D8& y) noexcept { return _mm512_sub_pd(x.v, y.v); }
    friend D8 operator*(const D8& x, const D8& y) noexcept { return _mm512_mul_pd(x.v, y.v); }
    friend D8 operator/(const D8& x, const D8& y) noexcept { return _mm512_div_pd(x.v, y.v); }
};

// Keep the native unpack order. Only scalar retries need the inverse
// permutation, and their destinations may alias either input.
struct Complex8 {
    D8 real, imag;
    template <ComplexScalar T> static unsigned first(unsigned mask) noexcept {
        const auto bit = std::countr_zero(mask);
        if constexpr (std::same_as<T, Complex<float>>) {
            constexpr unsigned order[]{0, 1, 4, 5, 2, 3, 6, 7};
            return order[bit];
        } else {
            constexpr unsigned order[]{0, 4, 1, 5, 2, 6, 3, 7};
            return order[bit];
        }
    }
    template <ComplexScalar T> static Complex8 read(VectorView<T> x, std::size_t i) noexcept {
        if (x.size() == 1) return {x[0].real(), x[0].imag()};
        return load(x.data() + i);
    }
    template <ComplexScalar T> static Complex8 load(const T* x) noexcept {
        const auto* p = reinterpret_cast<const typename T::value_type*>(x);
        if constexpr (std::same_as<T, Complex<float>>) {
            const auto a = _mm256_loadu_ps(p), b = _mm256_loadu_ps(p + 8);
            return {_mm512_cvtps_pd(_mm256_shuffle_ps(a, b, 0x88)),
                    _mm512_cvtps_pd(_mm256_shuffle_ps(a, b, 0xdd))};
        } else {
            const auto a = _mm512_loadu_pd(p), b = _mm512_loadu_pd(p + 8);
            return {_mm512_unpacklo_pd(a, b), _mm512_unpackhi_pd(a, b)};
        }
    }
    template <ComplexScalar T> void store(T* out) const noexcept {
        auto* p = reinterpret_cast<typename T::value_type*>(out);
        if constexpr (std::same_as<T, Complex<float>>) {
            const auto a = _mm512_cvtpd_ps(real.v), b = _mm512_cvtpd_ps(imag.v);
            _mm256_storeu_ps(p, _mm256_unpacklo_ps(a, b));
            _mm256_storeu_ps(p + 8, _mm256_unpackhi_ps(a, b));
        } else {
            _mm512_storeu_pd(p, _mm512_unpacklo_pd(real.v, imag.v));
            _mm512_storeu_pd(p + 8, _mm512_unpackhi_pd(real.v, imag.v));
        }
    }
};
} // namespace radix::backend::avx512
