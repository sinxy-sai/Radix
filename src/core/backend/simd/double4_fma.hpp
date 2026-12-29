#pragma once

#include "double4.hpp"

namespace radix::backend::avx2 {

struct FusedProducts {
    static D4 fma(D4 x, D4 y, D4 z) noexcept { return _mm256_fmadd_pd(x.v, y.v, z.v); }
    static D4 error(D4 a, D4 b, D4 p) noexcept { return _mm256_fmsub_pd(a.v, b.v, p.v); }
    static D4 residual(D4 a, D4 b, D4 p) noexcept { return _mm256_fnmadd_pd(a.v, b.v, p.v); }
    static D4 product_radius(D4 hi, D4 scale) noexcept {
        const auto cancel = _mm256_and_pd(_mm256_cmp_pd(hi.v, _mm256_setzero_pd(), _CMP_EQ_OQ),
                                          _mm256_cmp_pd(scale.v, _mm256_set1_pd(0x1p-900), _CMP_GE_OQ));
        const auto r = _mm256_fmadd_pd(scale.v, _mm256_set1_pd(0x1p-99), _mm256_set1_pd(0x1p-1022));
        return _mm256_andnot_pd(cancel, r);
    }
    static D4 abs(D4 z) noexcept { return magnitude(z); }
};

} // namespace radix::backend::avx2
