#pragma once

#include "update.hpp"
#include "paired.hpp"
#include "core/backend/simd/fp64.hpp"
#include "core/backend/simd/transpose4.hpp"

#include <utility>

namespace radix::linalg::detail {
namespace {

using namespace backend::simd;

RADIX_KERNEL_INLINE void rank_one(const Update& u) noexcept {
    for (std::size_t i = 0; i < u.rows; ++i) {
        auto* c = u.c + i * u.ldc;
        const auto a = splat(u.a[i * u.lda]);
        std::size_t j = 0;
        for (; j + lanes <= u.cols; j += lanes)
            write_unaligned(c + j, minus_product(a, unaligned(u.b + j), unaligned(c + j)));
#ifdef RADIX_SIMD_512
        if (j < u.cols) {
            const auto mask = static_cast<__mmask8>((1u << (u.cols - j)) - 1);
            const auto b = _mm512_maskz_loadu_pd(mask, u.b + j), v = _mm512_maskz_loadu_pd(mask, c + j);
            _mm512_mask_storeu_pd(c + j, mask, minus_product(a, b, v));
        }
#else
        for (; j < u.cols; ++j) {
            const auto v = _mm_fnmadd_sd(_mm256_castpd256_pd128(a), _mm_load_sd(u.b + j), _mm_load_sd(c + j));
            _mm_store_sd(c + j, v);
        }
#endif
    }
}

// With one right-hand side there are no independent columns. Transpose
// four rows in registers and keep each original FMA chain in its own lane.
template <int Groups> RADIX_KERNEL_INLINE void update_vector(const Update& u, std::size_t row) noexcept {
    __m256d sums[Groups];
    for (int i = 0; i < Groups; ++i) sums[i] = _mm256_loadu_pd(u.c + row + 4 * i);
    for (std::size_t k = 0; k < u.depth; k += 4) {
        const auto x = _mm256_broadcast_sd(u.b + k), y = _mm256_broadcast_sd(u.b + k + 1);
        const auto z = _mm256_broadcast_sd(u.b + k + 2), w = _mm256_broadcast_sd(u.b + k + 3);
        for (int i = 0; i < Groups; ++i) {
            const auto col = Columns4::load(u.a + (row + 4 * i) * u.lda + k, u.lda);
            auto v = _mm256_fnmadd_pd(col.a, x, sums[i]);
            v = _mm256_fnmadd_pd(col.b, y, v);
            v = _mm256_fnmadd_pd(col.c, z, v);
            sums[i] = _mm256_fnmadd_pd(col.d, w, v);
        }
    }
    for (int i = 0; i < Groups; ++i) _mm256_storeu_pd(u.c + row + 4 * i, sums[i]);
}

// Register tiles are deliberately short on the dependency path of a
// triangular solve. In trailing updates each pair of right-hand vectors
// is reused for every row. Preserve the sequential FMA order along k.
template <std::size_t... I>
RADIX_KERNEL_INLINE void tile(const Update& u, const double* a, double* c, std::size_t j,
                              std::index_sequence<I...>) noexcept {
    V lo[]{unaligned(c + I * u.ldc + j)...};
    V hi[]{unaligned(c + I * u.ldc + j + lanes)...};
    for (std::size_t k = 0; k < u.depth; ++k) {
        const auto* b = u.b + k * u.ldb + j;
        const auto x = unaligned(b), y = unaligned(b + lanes);
        ((lo[I] = minus_product(splat(a[I * u.lda + k]), x, lo[I]),
          hi[I] = minus_product(splat(a[I * u.lda + k]), y, hi[I])),
         ...);
    }
    ((write_unaligned(c + I * u.ldc + j, lo[I]), write_unaligned(c + I * u.ldc + j + lanes, hi[I])), ...);
}

template <int Rows> RADIX_KERNEL_INLINE void block(const Update& u, std::size_t row) noexcept {
    const auto* a = u.a + row * u.lda;
    auto* c = u.c + row * u.ldc;
    std::size_t j = 0;
    for (; j + 2 * lanes <= u.cols; j += 2 * lanes) tile(u, a, c, j, std::make_index_sequence<Rows>{});
    if (j == u.cols) return;
    for (int i = 0; i < Rows; ++i) {
        auto tail = j;
        if (tail + lanes <= u.cols) {
            auto v = unaligned(c + i * u.ldc + tail);
            for (std::size_t k = 0; k < u.depth; ++k)
                v = minus_product(splat(a[i * u.lda + k]), unaligned(u.b + k * u.ldb + tail), v);
            write_unaligned(c + i * u.ldc + tail, v);
            tail += lanes;
        }
#ifdef RADIX_SIMD_512
        if (tail + 1 < u.cols) {
            const auto mask = static_cast<__mmask8>((1u << (u.cols - tail)) - 1);
            auto v = _mm512_maskz_loadu_pd(mask, c + i * u.ldc + tail);
            for (std::size_t k = 0; k < u.depth; ++k)
                v = minus_product(splat(a[i * u.lda + k]),
                                  _mm512_maskz_loadu_pd(mask, u.b + k * u.ldb + tail), v);
            _mm512_mask_storeu_pd(c + i * u.ldc + tail, mask, v);
            continue;
        }
#endif
        for (; tail < u.cols; ++tail) {
            auto v = _mm_load_sd(c + i * u.ldc + tail);
            for (std::size_t k = 0; k < u.depth; ++k)
                v = _mm_fnmadd_sd(_mm_load_sd(a + i * u.lda + k), _mm_load_sd(u.b + k * u.ldb + tail), v);
            _mm_store_sd(c + i * u.ldc + tail, v);
        }
    }
}

// Keep the right-hand sides in registers across the whole inner
// product and the pivot division. Lower and upper panels use the same
// increasing order for each row as the rectangular update.
template <int Groups, bool Upper>
RADIX_KERNEL_INLINE void triangular(const Diagonal& d, std::size_t j) noexcept {
    for (std::size_t step = Upper ? 0 : 1; step < d.rows; ++step) {
        const auto i = Upper ? d.rows - 1 - step : step;
        const auto* a = d.lu + i * d.n;
        auto* row = d.x + i * d.stride + j;
        V v[Groups];
        for (int group = 0; group < Groups; ++group) v[group] = unaligned(row + group * lanes);
        const auto end = Upper ? d.rows : i;
        for (std::size_t k = Upper ? i + 1 : 0; k < end; ++k) {
            const auto scale = splat(a[k]);
            const auto* b = d.x + k * d.stride + j;
            for (int group = 0; group < Groups; ++group)
                v[group] = minus_product(scale, unaligned(b + group * lanes), v[group]);
        }
        if constexpr (Upper) {
            const auto pivot = splat(a[i]);
            for (int group = 0; group < Groups; ++group) {
#ifdef RADIX_SIMD_512
                v[group] = _mm512_div_pd(v[group], pivot);
#else
                v[group] = _mm256_div_pd(v[group], pivot);
#endif
            }
        }
        for (int group = 0; group < Groups; ++group) write_unaligned(row + group * lanes, v[group]);
    }
}

template <bool Upper> void triangular(const Diagonal& d) noexcept {
    std::size_t j = 0;
    for (; j + 4 * lanes <= d.cols; j += 4 * lanes) triangular<4, Upper>(d, j);
    for (; j < d.cols; j += lanes) triangular<1, Upper>(d, j);
}

} // namespace
#ifdef RADIX_SIMD_512
void paired512(PairedBlock b) noexcept {
#else
void paired256(PairedBlock b) noexcept {
#endif
    paired_update(b, [](double* hi, double* lo, const double* u, const double* tail, numeric::Split<double> q,
                        std::size_t count) {
        const auto a = splat(q.hi), error = splat(q.lo);
        for (std::size_t j = 0; j < count; j += lanes) {
            const auto h = unaligned(hi + j), v = unaligned(u + j);
            const auto p = times(a, v);
            const auto cross = plus(times(a, unaligned(tail + j)), times(error, v));
            const auto e = minus(cross, minus_product(a, v, p));
            const auto d = minus(h, p);
            const auto z = minus(h, d);
            const auto t = plus(minus(h, plus(d, z)), minus(z, p));
            write_unaligned(hi + j, d);
            write_unaligned(lo + j, plus(unaligned(lo + j), minus(t, e)));
        }
    });
}
#ifdef RADIX_SIMD_512
void diagonal512(Diagonal d) noexcept {
#else
void diagonal256(Diagonal d) noexcept {
#endif
    if (d.upper)
        triangular<true>(d);
    else
        triangular<false>(d);
}

#ifdef RADIX_SIMD_512
void update512(Update u) noexcept {
#else
void update256(Update u) noexcept {
#endif
    if (u.depth == 1) return rank_one(u);
    std::size_t i = 0;
    if (u.cols == 1 && u.ldb == 1 && u.ldc == 1 && u.rows >= 4 && u.depth % 4 == 0) {
        for (; i + 16 <= u.rows; i += 16) update_vector<4>(u, i);
        for (; i + 4 <= u.rows; i += 4) update_vector<1>(u, i);
    }
#ifdef RADIX_SIMD_512
    for (; i + 8 <= u.rows; i += 8) block<8>(u, i);
#endif
    for (; i + 4 <= u.rows; i += 4) block<4>(u, i);
    for (; i < u.rows; ++i) block<1>(u, i);
}

} // namespace radix::linalg::detail
