#pragma once

// Included only from the two translation units compiled for AVX2 + FMA3.
#include <immintrin.h>

namespace radix::backend::math {

struct Fused {
    // The rounded product p is computed separately. Fused subtraction
    // recovers a*b-p in one instruction without rounding a*b again.
    static inline double residual(double a, double b, double p) noexcept {
        return _mm_cvtsd_f64(_mm_fmsub_sd(_mm_set_sd(a), _mm_set_sd(b), _mm_set_sd(p)));
    }

    template<class V>
    static inline V residual(const V& a, const V& b, const V& p) noexcept {
        return _mm256_fmsub_pd(a.v, b.v, p.v);
    }

    static inline double difference(double x, double a, double b) noexcept {
        return _mm_cvtsd_f64(_mm_fnmadd_sd(_mm_set_sd(a), _mm_set_sd(b), _mm_set_sd(x)));
    }

    template<class V>
    static inline V difference(const V& x, const V& a, const V& b) noexcept {
        return _mm256_fnmadd_pd(a.v, b.v, x.v);
    }
};

}  // namespace radix::backend::math
