#pragma once

#include "double4.hpp"
#include <bit>

namespace radix::backend::avx2 {

// Preserve the native unpack order within each 128-bit lane. The inverse
// interleave restores the order, saving two cross-lane shuffles per input.
struct Complex4 {
    D4 real, imag;

    // Convert a mask bit to an array index before retrying a lane.
    template <ComplexScalar T> static unsigned first(unsigned mask) noexcept {
        const unsigned bit = std::countr_zero(mask);
        if constexpr (std::same_as<T, Complex<float>>) return bit;
        constexpr unsigned order[]{0, 2, 1, 3};
        return order[bit];
    }

    template <ComplexScalar T> static Complex4 load(const T* x) noexcept {
        const auto* p = reinterpret_cast<const typename T::value_type*>(x);
        if constexpr (std::same_as<T, Complex<float>>) {
            const auto a = _mm_loadu_ps(p), b = _mm_loadu_ps(p + 4);
            return {_mm256_cvtps_pd(_mm_shuffle_ps(a, b, 0x88)), _mm256_cvtps_pd(_mm_shuffle_ps(a, b, 0xdd))};
        } else {
            const auto a = _mm256_loadu_pd(p), b = _mm256_loadu_pd(p + 4);
            return {_mm256_unpacklo_pd(a, b), _mm256_unpackhi_pd(a, b)};
        }
    }

    template <ComplexScalar T> static Complex4 read(VectorView<T> x, std::size_t offset) noexcept {
        if (x.size() == 1) return {x[0].real(), x[0].imag()};
        return load(x.data() + offset);
    }

    template <ComplexScalar T> void store(T* out) const noexcept {
        auto* p = reinterpret_cast<typename T::value_type*>(out);
        if constexpr (std::same_as<T, Complex<float>>) {
            const auto a = _mm256_cvtpd_ps(real.v), b = _mm256_cvtpd_ps(imag.v);
            _mm_storeu_ps(p, _mm_unpacklo_ps(a, b));
            _mm_storeu_ps(p + 4, _mm_unpackhi_ps(a, b));
        } else {
            _mm256_storeu_pd(p, _mm256_unpacklo_pd(real.v, imag.v));
            _mm256_storeu_pd(p + 4, _mm256_unpackhi_pd(real.v, imag.v));
        }
    }
};

} // namespace radix::backend::avx2
