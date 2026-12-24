#pragma once

#include "gemm.hpp"
#include "backend/compensated.hpp"

#include <immintrin.h>

namespace radix::linalg::detail::simd {
namespace {

// This header is instantiated once per ISA with internal linkage. The caller
// dispatches before entering the separately compiled wide translation unit.
#ifdef RADIX_GEMM_WIDE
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

// One row, two vectors. For binary64 the large common bias keeps both
// successive high parts in the same binade. Their subtraction is exact.
template<bool Compensate>
struct Row {
    V h0, h1, l0, l1;

    RADIX_KERNEL_INLINE void begin(const Block& p, std::size_t offset) noexcept {
        h0 = p.first ? splat(p.bias) : read(p.high + offset);
        h1 = p.first ? splat(p.bias) : read(p.high + offset + lanes);
        if constexpr (Compensate) {
            l0 = p.first ? splat(0.) : read(p.low + offset);
            l1 = p.first ? splat(0.) : read(p.low + offset + lanes);
        }
    }

    RADIX_KERNEL_INLINE void step(V a, V b0, V b1) noexcept {
        const V x = madd(a, b0, h0), y = madd(a, b1, h1);
        if constexpr (Compensate) {
            l0 = plus(l0, madd(a, b0, minus(h0, x)));
            l1 = plus(l1, madd(a, b1, minus(h1, y)));
        }
        h0 = x;
        h1 = y;
    }

    RADIX_KERNEL_INLINE void end(const Block& p, std::size_t offset) const noexcept {
        write(p.high + offset, h0);
        write(p.high + offset + lanes, h1);
        if constexpr (Compensate) {
            write(p.low + offset, l0);
            write(p.low + offset + lanes, l1);
        }
    }
};

template<bool Compensate>
void panel_kernel(const Block& p) noexcept {
    constexpr int rows = Compensate ? lanes / 2 : lanes;
    for (std::size_t j = 0; j < panel_cols; j += 2 * lanes) {
        for (std::size_t i = 0; i < p.rows; i += rows) {
            const auto offset = i * nc + j;
            Row<Compensate> r0, r1;
            [[maybe_unused]] Row<Compensate> r2, r3, r4, r5, r6, r7;
            r0.begin(p, offset);
            r1.begin(p, offset + nc);
            if constexpr (rows >= 4) {
                r2.begin(p, offset + 2 * nc);
                r3.begin(p, offset + 3 * nc);
            }
            if constexpr (rows >= 8) {
                r4.begin(p, offset + 4 * nc);
                r5.begin(p, offset + 5 * nc);
                r6.begin(p, offset + 6 * nc);
                r7.begin(p, offset + 7 * nc);
            }
            const double* a = p.a + i * p.stride;
            const double* b = p.b + j;
            const auto stride = p.stride;
            for (std::size_t k = 0; k < p.depth; ++k) {
                const V b0 = read(b + k * panel_cols), b1 = read(b + k * panel_cols + lanes);
                r0.step(splat(a[k]), b0, b1);
                r1.step(splat(a[k + stride]), b0, b1);
                if constexpr (rows >= 4) {
                    r2.step(splat(a[k + 2 * stride]), b0, b1);
                    r3.step(splat(a[k + 3 * stride]), b0, b1);
                }
                if constexpr (rows >= 8) {
                    r4.step(splat(a[k + 4 * stride]), b0, b1);
                    r5.step(splat(a[k + 5 * stride]), b0, b1);
                    r6.step(splat(a[k + 6 * stride]), b0, b1);
                    r7.step(splat(a[k + 7 * stride]), b0, b1);
                }
            }
            r0.end(p, offset);
            r1.end(p, offset + nc);
            if constexpr (rows >= 4) {
                r2.end(p, offset + 2 * nc);
                r3.end(p, offset + 3 * nc);
            }
            if constexpr (rows >= 8) {
                r4.end(p, offset + 4 * nc);
                r5.end(p, offset + 5 * nc);
                r6.end(p, offset + 6 * nc);
                r7.end(p, offset + 7 * nc);
            }
        }
    }
}

}  // namespace
}  // namespace radix::linalg::detail::simd
