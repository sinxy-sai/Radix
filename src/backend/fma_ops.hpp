#pragma once

// Included only from the two translation units compiled for AVX2 + FMA3.
#include <immintrin.h>
#include <cmath>

namespace radix::backend::math {

struct Fused {
    static constexpr bool fused = true;

    // In a translation unit targeting FMA3, scalar fma lowers directly
    // to the hardware instruction without assembling three XMM values.
    static inline double madd(double a, double b, double c) noexcept {
        return std::fma(a, b, c);
    }

    template<class V>
    static inline V madd(const V& a, const V& b, const V& c) noexcept {
        return _mm256_fmadd_pd(a.v, b.v, c.v);
    }

    // The rounded product p is computed separately. Fused subtraction
    // recovers a*b-p in one instruction without rounding a*b again.
    static inline double residual(double a, double b, double p) noexcept {
        return std::fma(a, b, -p);
    }

    template<class V>
    static inline V residual(const V& a, const V& b, const V& p) noexcept {
        return _mm256_fmsub_pd(a.v, b.v, p.v);
    }

    static inline double difference(double x, double a, double b) noexcept {
        return std::fma(-a, b, x);
    }

    template<class V>
    static inline V difference(const V& x, const V& a, const V& b) noexcept {
        return _mm256_fnmadd_pd(a.v, b.v, x.v);
    }
};

}  // namespace radix::backend::math
