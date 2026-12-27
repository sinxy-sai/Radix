#pragma once

#include "core/compiler.hpp"
#include <immintrin.h>
#include <cstddef>

namespace radix::backend::simd {
namespace {

// Four columns of a 4-by-4 row-major submatrix. The same loads serve
// column-oriented panel factorization and row-parallel substitution.
struct Columns4 {
    __m256d a, b, c, d;

    static RADIX_KERNEL_INLINE Columns4 load(const double* src, std::size_t ld) noexcept {
        const auto x = _mm256_loadu_pd(src), y = _mm256_loadu_pd(src + ld);
        const auto z = _mm256_loadu_pd(src + 2 * ld), w = _mm256_loadu_pd(src + 3 * ld);
        const auto p = _mm256_unpacklo_pd(x, y), q = _mm256_unpackhi_pd(x, y);
        const auto r = _mm256_unpacklo_pd(z, w), s = _mm256_unpackhi_pd(z, w);
        return {_mm256_permute2f128_pd(p, r, 0x20), _mm256_permute2f128_pd(q, s, 0x20),
                _mm256_permute2f128_pd(p, r, 0x31), _mm256_permute2f128_pd(q, s, 0x31)};
    }

    RADIX_KERNEL_INLINE void store(double* dst, std::size_t pitch) const noexcept {
        _mm256_storeu_pd(dst, a);
        _mm256_storeu_pd(dst + pitch, b);
        _mm256_storeu_pd(dst + 2 * pitch, c);
        _mm256_storeu_pd(dst + 3 * pitch, d);
    }
};

} // namespace
} // namespace radix::backend::simd
