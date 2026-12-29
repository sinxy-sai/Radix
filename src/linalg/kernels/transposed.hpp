#pragma once

#include "dispatch.hpp"
#include "rounding.hpp"
#include "core/numeric/shift_bound.hpp"
#include "core/backend/simd/fp64.hpp"

#include <cmath>
#include <limits>
#include <radix/core/workspace.hpp>

namespace radix::linalg::detail::simd {
namespace {
using namespace backend::simd;

// x^T A streams strips of contiguous columns. Short panels keep hot
// rows in the cache even when the leading dimension is a power of two.
// Only the residual (or the widened float sum) restarts at each panel.
struct ColumnSums {
    double *high, *low, *check;
};

template <Real T> struct ColumnChain {
    V high, low, check;

    RADIX_KERNEL_INLINE void init(const ColumnSums& sums, std::size_t j, double bias, bool first) {
        if constexpr (std::same_as<T, double>)
            high = first ? splat(bias) : read(sums.high + j);
        else
            high = splat(0.);
        low = splat(0.);
        check = first ? splat(0.) : read(sums.check + j);
    }
    RADIX_KERNEL_INLINE void accumulate(V x, V a, V offset) {
        if constexpr (std::same_as<T, double>) {
            const V next = madd(x, a, high);
            low = plus(low, madd(x, a, minus(high, next)));
            high = next;
            check = record_changes(check, next, offset);
        } else {
            high = madd(x, a, high);
            check = madd(a, a, check);
        }
    }
    RADIX_KERNEL_INLINE void store(ColumnSums& sums, std::size_t j, bool first) {
        if constexpr (std::same_as<T, double>) {
            if (!first) low = plus(low, read(sums.low + j));
            write(sums.low + j, low);
        } else if (!first)
            high = plus(high, read(sums.high + j));
        write(sums.high + j, high);
        write(sums.check + j, check);
    }
};

template <bool UnrollRows = false, Real T, std::size_t... I>
RADIX_KERNEL_INLINE void panel(ColumnSums& sums, const T* p, std::size_t stride, VectorView<T> x,
                               std::size_t j, double bias, bool first, std::index_sequence<I...>) {
    ColumnChain<T> cols[sizeof...(I)];
    (cols[I].init(sums, j + I * lanes, bias, first), ...);
    const auto step = [&](std::size_t i) {
        const auto v = splat(x[i]);
        const auto* row = p + i * stride;
        (cols[I].accumulate(v, unaligned(row + I * lanes), splat(bias)), ...);
    };
    if constexpr (UnrollRows) {
        step(0);
        step(1);
        step(2);
        step(3);
        step(4);
        step(5);
        step(6);
        step(7);
    } else
        for (std::size_t i = 0; i < x.size(); ++i) step(i);
    (cols[I].store(sums, j + I * lanes, first), ...);
}

#ifdef RADIX_SIMD_512
// Read eight rows sequentially. Accumulate each column of this panel
// independently, then merge it with the previous panels. Keep the
// squared norms live across panels for the same Cauchy bound.
template <std::size_t... I>
RADIX_KERNEL_INLINE void float_strip(ColumnSums sums, const float* base, std::size_t stride, const float* x,
                                     std::size_t width, std::index_sequence<I...>) {
    const V factors[]{splat(x[I])...};
    for (std::size_t j = 0; j < width; j += 2 * lanes) {
        auto h0 = splat(0.), h1 = h0, c0 = read(sums.check + j), c1 = read(sums.check + j + lanes);
        const auto step = [&](std::size_t i) {
            const auto* p = base + i * stride + j;
            const auto l = unaligned(p), r = unaligned(p + lanes);
            h0 = madd(l, factors[i], h0);
            c0 = madd(l, l, c0);
            h1 = madd(r, factors[i], h1);
            c1 = madd(r, r, c1);
        };
        (step(I), ...);
        write(sums.high + j, plus(h0, read(sums.high + j)));
        write(sums.high + j + lanes, plus(h1, read(sums.high + j + lanes)));
        write(sums.check + j, c0);
        write(sums.check + j + lanes, c1);
    }
}
#endif

// The endpoints include slack for rounding in the error estimates
// themselves. Test each packed result before committing its vector.
// Treat opposite signs of zero as different candidate results.
template <Real T>
RADIX_KERNEL_INLINE bool publish(const ColumnSums& sums, std::size_t j, T* out,
                                 const numeric::ShiftBound& g) {
    const auto h = read(sums.high + j), check = read(sums.check + j);
    if constexpr (std::same_as<T, float>) {
        const auto margin = product_radius(check, g.bound);
        return !(outside(check, splat(std::numeric_limits<double>::max())) | narrow_interval(h, margin, out));
    } else {
        const auto a = minus(h, splat(g.bias)), b = read(sums.low + j);
        return !(unsigned(escaped<0>(check)) | merge_interval(a, b, splat(g.bound * 2), out));
    }
}

template <Real T>
void transposed(MatrixView<T> a, VectorView<T> x, T* out, std::size_t begin, std::size_t end,
                double measure) {
    const auto width = end - begin;
    const auto k = x.size();
    const bool stream = width > strip_width && (std::same_as<T, double> || width >= 1536);
#ifdef RADIX_SIMD_512
    const bool strips = std::same_as<T, float> && width >= 320 && width % 16 == 0 && k >= 8;
#else
    constexpr bool strips = false;
#endif
    const std::size_t strip_depth = stream || strips ? 8 : width <= 256 ? 64 : 64 / sizeof(T);
    const auto blocks = (k + strip_depth - 1) / strip_depth;
    const double length = static_cast<double>(std::min(k, strip_depth) + blocks);
    // Check that all shifted highs stayed in the binade of the bias.
    // No horizontal fold is needed for this orientation.
    // |r_i| <= u B. A residual crosses at most strip_depth+blocks roundings
    // including its FMA. B >= 2^-880 leaves ample underflow slack.
    numeric::ShiftBound g{};
    if constexpr (std::same_as<T, double>) {
        g = numeric::ShiftBound::make(estimated_product(a.row(0).data() + begin, measure), k);
        g.bound = g.bias * (static_cast<double>(k) * length * 0x1p-106);
    } else
        g.bound = squared_radius(measure, length);
    constexpr std::size_t arrays = std::same_as<T, double> ? 3 : 2;
    // A partial vector gets a full slot. Keep each base 64-byte aligned
    // and reserve the third array only when accumulating low words.
    const auto pitch = (width + 7) / 8 * 8;
    alignas(64) double local[arrays * strip_width];
    memory::Workspace workspace;
    auto* data = pitch <= strip_width ? local : workspace.get<double>(arrays * pitch).data();
    ColumnSums sums{data, arrays == 3 ? data + 2 * pitch : nullptr, data + pitch};
    if (strips) std::fill_n(data, 2 * pitch, 0.);
    constexpr int chains = lanes == 8 && std::same_as<T, float> ? 8 : 4;
    for (std::size_t start = 0; start < k; start += strip_depth) {
        const auto part = x.subspan(start, std::min(strip_depth, k - start));
        const auto* base = a.storage().data() + start * a.row_stride() + begin;
#ifdef RADIX_SIMD_512
        if constexpr (std::same_as<T, float>) {
            if (strips && part.size() == 8) {
                float_strip(sums, base, a.row_stride(), part.data(), width, std::make_index_sequence<8>{});
                continue;
            }
        }
#endif
        std::size_t j = 0;
        // For wide strips keep eight contiguous row streams in flight.
        // Shorter strips use the original column chains to reuse x.
        if (stream && part.size() == 8) {
            constexpr auto streams = std::same_as<T, float> ? 2 : 1;
            for (; j + streams * lanes <= width; j += streams * lanes)
                panel<true>(sums, base + j, a.row_stride(), part, j, g.bias, !start,
                            std::make_index_sequence<streams>{});
        }
        for (; j + chains * lanes <= width; j += chains * lanes)
            panel(sums, base + j, a.row_stride(), part, j, g.bias, !start,
                  std::make_index_sequence<chains>{});
        if constexpr (chains == 8) {
            if (j + 4 * lanes <= width) {
                panel(sums, base + j, a.row_stride(), part, j, g.bias, !start, std::make_index_sequence<4>{});
                j += 4 * lanes;
            }
        }
        for (; j + 2 * lanes <= width; j += 2 * lanes)
            panel(sums, base + j, a.row_stride(), part, j, g.bias, !start, std::make_index_sequence<2>{});
        // The last short group reads a full in-bounds vector. It owns
        // separate workspace and only publishes the distinct lanes.
        for (; j < width; j += lanes)
            panel(sums, base + std::min(j, width - lanes), a.row_stride(), part, j, g.bias, !start,
                  std::make_index_sequence<1>{});
    }
    const auto skip = (lanes - width % lanes) % lanes;
    const auto full = width - width % lanes;
    for (std::size_t j = 0; j < width; ++j) {
        if (!(j % lanes) && j < full && publish(sums, j, out + begin + j, g)) {
            j += lanes - 1;
            continue;
        }
        const auto index = j < full ? j : j + skip;
        const auto terms = [&](std::size_t i) { return std::pair{x[i], a(i, begin + j)}; };
        if constexpr (std::same_as<T, double>) {
            if (std::bit_cast<std::int64_t>(sums.check[index]) & leading_mask<0>) {
                out[begin + j] = numeric::products<T>(k, terms);
                continue;
            }
            out[begin + j] =
                Accumulator<T>::bounded(sums.high[index] - g.bias, sums.low[index], g.bound).finish(k, terms);
        } else {
            const auto bound = std::sqrt(sums.check[index] * g.bound);
            out[begin + j] = Accumulator<T>::bounded(sums.high[index], 0., bound).finish(k, terms);
        }
    }
}

} // namespace
} // namespace radix::linalg::detail::simd
