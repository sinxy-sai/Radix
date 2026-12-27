#pragma once

#include <radix/core/types.hpp>
#include "core/backend/compensated.hpp"

#include <immintrin.h>

namespace radix::backend::simd {
namespace {

// Common operations for the separately compiled AVX2 and AVX-512 kernels.
#ifdef RADIX_SIMD_512
using V = __m512d;
constexpr int lanes = 8;
RADIX_KERNEL_INLINE V read(const double* p) noexcept { return _mm512_load_pd(p); }
RADIX_KERNEL_INLINE void write(double* p, V v) noexcept { _mm512_store_pd(p, v); }
RADIX_KERNEL_INLINE V splat(double x) noexcept { return _mm512_set1_pd(x); }
RADIX_KERNEL_INLINE V plus(V a, V b) noexcept { return _mm512_add_pd(a, b); }
RADIX_KERNEL_INLINE V minus(V a, V b) noexcept { return _mm512_sub_pd(a, b); }
RADIX_KERNEL_INLINE V madd(V a, V b, V c) noexcept { return _mm512_fmadd_pd(a, b, c); }
#else
using V = __m256d;
constexpr int lanes = 4;
RADIX_KERNEL_INLINE V read(const double* p) noexcept { return _mm256_load_pd(p); }
RADIX_KERNEL_INLINE void write(double* p, V v) noexcept { _mm256_store_pd(p, v); }
RADIX_KERNEL_INLINE V splat(double x) noexcept { return _mm256_set1_pd(x); }
RADIX_KERNEL_INLINE V plus(V a, V b) noexcept { return _mm256_add_pd(a, b); }
RADIX_KERNEL_INLINE V minus(V a, V b) noexcept { return _mm256_sub_pd(a, b); }
RADIX_KERNEL_INLINE V madd(V a, V b, V c) noexcept { return _mm256_fmadd_pd(a, b, c); }
#endif

#ifdef RADIX_SIMD_512
RADIX_KERNEL_INLINE V unaligned(const float* p) noexcept { return _mm512_cvtps_pd(_mm256_loadu_ps(p)); }
RADIX_KERNEL_INLINE V unaligned(const double* p) noexcept { return _mm512_loadu_pd(p); }
RADIX_KERNEL_INLINE V absolute(V x) noexcept {
    return _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(x), _mm512_set1_epi64(0x7fffffffffffffffLL)));
}
RADIX_KERNEL_INLINE V greater(V x, V y) noexcept { return _mm512_max_pd(x, y); }
RADIX_KERNEL_INLINE double horizontal(V x) noexcept { return _mm512_reduce_add_pd(x); }
RADIX_KERNEL_INLINE double peak_lane(V x) noexcept { return _mm512_reduce_max_pd(x); }
#else
RADIX_KERNEL_INLINE V unaligned(const float* p) noexcept { return _mm256_cvtps_pd(_mm_loadu_ps(p)); }
RADIX_KERNEL_INLINE V unaligned(const double* p) noexcept { return _mm256_loadu_pd(p); }
RADIX_KERNEL_INLINE V absolute(V x) noexcept { return _mm256_andnot_pd(_mm256_set1_pd(-0.), x); }
RADIX_KERNEL_INLINE V greater(V x, V y) noexcept { return _mm256_max_pd(x, y); }
RADIX_KERNEL_INLINE double horizontal(V x) noexcept {
    const auto pair = _mm_add_pd(_mm256_castpd256_pd128(x), _mm256_extractf128_pd(x, 1));
    return _mm_cvtsd_f64(_mm_add_sd(pair, _mm_unpackhi_pd(pair, pair)));
}
RADIX_KERNEL_INLINE double peak_lane(V x) noexcept {
    const auto pair = _mm_max_pd(_mm256_castpd256_pd128(x), _mm256_extractf128_pd(x, 1));
    return _mm_cvtsd_f64(_mm_max_sd(pair, _mm_unpackhi_pd(pair, pair)));
}
#endif

RADIX_KERNEL_INLINE V times(V a, V b) noexcept {
#ifdef RADIX_SIMD_512
    return _mm512_mul_pd(a,b);
#else
    return _mm256_mul_pd(a,b);
#endif
}

RADIX_KERNEL_INLINE V minus_product(V a, V b, V c) noexcept {
#ifdef RADIX_SIMD_512
    return _mm512_fnmadd_pd(a,b,c);
#else
    return _mm256_fnmadd_pd(a,b,c);
#endif
}

RADIX_KERNEL_INLINE void write_unaligned(double* p, V v) noexcept {
#ifdef RADIX_SIMD_512
    _mm512_storeu_pd(p,v);
#else
    _mm256_storeu_pd(p,v);
#endif
}

}  // namespace
}  // namespace radix::backend::simd
