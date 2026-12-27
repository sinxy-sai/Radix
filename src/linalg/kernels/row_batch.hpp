#pragma once

#include "rounding.hpp"
#include "core/numeric/shift_bound.hpp"
#include <radix/linalg/products.hpp>

#include <bit>
#include <limits>
#include <utility>

namespace radix::linalg::detail::simd {
namespace {
using namespace backend::simd;

// Fold one row into each lane. Pair adjacent elements before combining
// pairs of rows. The last shuffles combine 128-bit groups of partial sums.
#ifdef RADIX_SIMD_512
RADIX_KERNEL_INLINE V row_sums(V a, V b, V c, V d, V e, V f, V g, V h) noexcept {
    const auto two = [](V x, V y) { return plus(_mm512_unpacklo_pd(x, y), _mm512_unpackhi_pd(x, y)); };
    const auto join = [](V x, V y) {
        return plus(_mm512_shuffle_f64x2(x, y, 0x88), _mm512_shuffle_f64x2(x, y, 0xdd));
    };
    return join(join(two(a, b), two(c, d)), join(two(e, f), two(g, h)));
}
#else
RADIX_KERNEL_INLINE V row_sums(V a, V b, V c, V d) noexcept {
    const auto two = [](V x, V y) { return plus(_mm256_unpacklo_pd(x, y), _mm256_unpackhi_pd(x, y)); };
    const V x = two(a, b), y = two(c, d);
    return plus(_mm256_permute2f128_pd(x, y, 0x20), _mm256_permute2f128_pd(x, y, 0x31));
}
#endif

template <Real T> RADIX_KERNEL_INLINE V partial(const T* p, std::size_t count) noexcept {
#ifdef RADIX_SIMD_512
    const auto mask = static_cast<__mmask8>((1u << count) - 1);
    if constexpr (std::same_as<T, double>)
        return _mm512_maskz_loadu_pd(mask, p);
    else
        return _mm512_cvtps_pd(_mm512_castps512_ps256(_mm512_maskz_loadu_ps(mask, p)));
#else
    if constexpr (std::same_as<T, double>) {
        const auto mask = _mm256_cmpgt_epi64(_mm256_set1_epi64x(count), _mm256_setr_epi64x(0, 1, 2, 3));
        return _mm256_maskload_pd(p, mask);
    } else {
        const auto mask =
            _mm_cmpgt_epi32(_mm_set1_epi32(static_cast<int>(count)), _mm_setr_epi32(0, 1, 2, 3));
        return _mm256_cvtps_pd(_mm_maskload_ps(p, mask));
    }
#endif
}

// For binary64 the offset 1.625 B is centered in [1.5 B, 1.75 B).
// The check on the leading bits bounds the magnitude of each de-biased
// high by B/8. Folding up to eight such values on the same grid is exact.
// The recovered low words cross at most ceil(k/lanes)+3 additions.
// For binary32 products are exact. Use the same path length and the
// Cauchy-Schwarz inequality to bound the widened dot.
template <Real T, std::size_t... I>
RADIX_KERNEL_INLINE void accumulate_rows(const T* a, std::size_t stride, VectorView<T> x, V* high, V* low,
                                         V* check, V offset, std::index_sequence<I...>) {
    ((high[I] = offset, low[I] = splat(0.), check[I] = splat(0.)), ...);
    const auto step = [&](std::size_t i, V v, V y) {
        const auto next = madd(v, y, high[i]);
        if constexpr (std::same_as<T, double>) {
            low[i] = plus(low[i], madd(v, y, minus(high[i], next)));
            check[i] = record_changes(check[i], next, offset);
        } else {
            check[i] = madd(v, v, check[i]);
        }
        high[i] = next;
    };
    const auto n = x.size();
    std::size_t j = 0;
    for (; j + lanes <= n; j += lanes) {
        const auto y = unaligned(x.data() + j);
        (step(I, unaligned(a + I * stride + j), y), ...);
    }
    if (j < n) {
        const auto y = partial(x.data() + j, n - j);
        (step(I, partial(a + I * stride + j, n - j), y), ...);
    }
}

template <Real T, std::size_t... I>
RADIX_KERNEL_INLINE unsigned row_batch(const T* a, std::size_t stride, VectorView<T> x, T* out,
                                       numeric::ShiftBound g, std::index_sequence<I...>) {
    V high[lanes], low[lanes], check[lanes];
    const auto offset = splat(g.bias);
    if constexpr (std::same_as<T, double>) {
        // Each row needs three accumulators. Finishing half the rows
        // before starting the rest keeps the inner loop in registers.
        constexpr auto half = lanes / 2;
        constexpr auto indices = std::make_index_sequence<half>{};
        accumulate_rows(a, stride, x, high, low, check, offset, indices);
        accumulate_rows(a + half * stride, stride, x, high + half, low + half, check + half, offset, indices);
    } else {
        accumulate_rows(a, stride, x, high, low, check, offset, std::index_sequence<I...>{});
    }
    if constexpr (std::same_as<T, double>) {
        const V h = row_sums(minus(high[I], offset)...), l = row_sums(low[I]...);
        const unsigned invalid = ((unsigned(escaped<2>(check[I])) << I) | ...);
        return invalid | merge_interval(h, l, splat(g.bound), out);
    } else {
        const V total = row_sums(check[I]...);
        const V h = row_sums(high[I]...);
        return outside(total, splat(std::numeric_limits<double>::max())) |
               narrow_interval(h, product_radius(total, g.bound), out);
    }
}

template <Real T>
std::size_t batch_rows(MatrixView<T> a, VectorView<T> x, T* out, std::size_t begin, std::size_t end,
                       double measure) {
    const auto n = x.size();
    const auto length = double((n + lanes - 1) / lanes + 4);
    numeric::ShiftBound g{};
    if constexpr (std::same_as<T, double>) {
        g = numeric::ShiftBound::make(estimated_product(a.row(begin).data(), measure), n);
        g.bias += g.bias / 12.;
        g.bound = g.bias * (double(n) * length * 0x1p-105);
    } else
        g.bound = squared_radius(measure, length);
    auto i = begin;
    for (; i + lanes <= end; i += lanes) {
        auto mask =
            row_batch(a.row(i).data(), a.row_stride(), x, out + i, g, std::make_index_sequence<lanes>{});
        // A different scale can invalidate a whole batch. Retry it with
        // measured peaks and keep them for subsequent batches.
        if constexpr (std::same_as<T, double>)
            if (std::popcount(mask) >= lanes / 2) break;
        while (mask) {
            const auto row = i + std::countr_zero(mask);
            out[row] = linalg::dot(a.row(row), x);
            mask &= mask - 1;
        }
    }
    return i;
}
} // namespace
} // namespace radix::linalg::detail::simd
