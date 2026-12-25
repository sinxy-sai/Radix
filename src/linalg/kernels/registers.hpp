#pragma once

#include "gemm.hpp"
#include "backend/simd/fp64.hpp"

namespace radix::linalg::detail::simd {
namespace {
using namespace backend::simd;

// One row, two vectors. For binary64 the large common bias keeps both
// successive high parts in the same binade. Their subtraction is exact.
template<bool Compensate, bool Paired = false, bool Grid = false>
struct Row {
    V h0, h1, l0, l1;

    RADIX_KERNEL_INLINE void begin(const Block& p, std::size_t offset) noexcept {
        if constexpr (Compensate) {
            // Only paired panels carry the shared correction across blocks.
            h0 = Paired ? read(p.high + offset) : splat(p.bias);
            h1 = Paired ? read(p.high + offset + lanes) : splat(p.bias);
            l0 = Paired ? read(p.low + offset) : splat(0.);
            l1 = Paired ? read(p.low + offset + lanes) : splat(0.);
        } else {
            h0 = h1 = l0 = l1 = splat(0.);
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

    // Winograd's two cross differences are exact on the checked common grid.
    // Keep the temporaries local to each vector to fit the AVX2 register file.
    RADIX_KERNEL_INLINE void pair(V a0, V a1, V b00, V b01, V b10, V b11) noexcept {
        const auto x0 = minus(a0, b10), y0 = minus(b00, a1);
        const auto x1 = minus(a0, b11), y1 = minus(b01, a1);
        const auto t0 = madd(x0, y0, h0), t1 = madd(x1, y1, h1);
        l0 = plus(l0, madd(x0, y0, minus(h0, t0)));
        l1 = plus(l1, madd(x1, y1, minus(h1, t1)));
        h0 = t0;
        h1 = t1;
    }

    RADIX_KERNEL_INLINE void merge(const Block& p, std::size_t offset, V h, V l) const noexcept {
        // The global high part stays in a single binade. Subtracting
        // either bias and recovering the high increment are exact.
        const V block = Compensate ? minus(h, splat(p.bias)) : h;
        const V old = p.first ? splat(p.merge_bias) : read(p.high + offset);
        const V value = plus(old, block);
        const V error = minus(block, minus(value, old));
        V correction = Compensate ? plus(l, error) : error;
        if (!p.first) correction = plus(read(p.low + offset), correction);
        write(p.high + offset, value);
        write(p.low + offset, correction);
    }

    RADIX_KERNEL_INLINE void end(const Block& p, std::size_t offset) const noexcept {
        if constexpr (Grid || (Compensate && !Paired)) {
            if (p.merge_bias != 0.) {
                merge(p, offset, h0, l0);
                merge(p, offset + lanes, h1, l1);
                return;
            }
        }
        if constexpr (!Compensate) {
            if (!p.first) {
                write(p.high + offset, plus(read(p.high + offset), h0));
                write(p.high + offset + lanes, plus(read(p.high + offset + lanes), h1));
                return;
            }
        }
        write(p.high + offset, h0);
        write(p.high + offset + lanes, h1);
        if constexpr (Compensate) {
            write(p.low + offset, l0);
            write(p.low + offset + lanes, l1);
        }
    }
};

// The first panel already contains the shared row and column
// products. All depth boundaries are even except possibly the very last.
void paired_kernel(const Block& p) noexcept {
    constexpr std::size_t rows = lanes == 8 ? 2 : 1;
    for (std::size_t j = 0; j < panel_cols; j += 2 * lanes) {
        for (std::size_t i = 0; i < p.rows; i += rows) {
            const auto offset = i * nc + j;
            Row<true, true> r0;
            [[maybe_unused]] Row<true, true> r1;
            r0.begin(p, offset);
            if constexpr (rows == 2) r1.begin(p, offset + nc);
            const double* a = p.a + i * p.stride;
            const auto stride = p.stride;
            const auto pair = [&](std::size_t k) {
                const double* b = p.b + k * panel_cols + j;
                const V b00 = read(b), b01 = read(b + lanes);
                const V b10 = read(b + panel_cols), b11 = read(b + panel_cols + lanes);
                r0.pair(splat(a[k]), splat(a[k + 1]), b00, b01, b10, b11);
                if constexpr (rows == 2)
                    r1.pair(splat(a[stride + k]), splat(a[stride + k + 1]), b00, b01, b10, b11);
            };
            // Two pairs per iteration fit the wider register file.
            std::size_t k = 0;
            if constexpr (lanes == 8) {
                for (; k + 3 < p.depth; k += 4) {
                    pair(k);
                    pair(k + 2);
                }
            }
            for (; k + 1 < p.depth; k += 2) pair(k);
            if (k < p.depth) {
                const double* b = p.b + k * panel_cols + j;
                r0.step(splat(a[k]), read(b), read(b + lanes));
                if constexpr (rows == 2) r1.step(splat(a[stride + k]), read(b), read(b + lanes));
            }
            r0.end(p, offset);
            if constexpr (rows == 2) r1.end(p, offset + nc);
        }
    }
}

// Independent even binary64 blocks need no scalar tail.
template<bool Compensate, bool Unroll = false, bool Grid = false>
void panel_kernel(const Block& p) noexcept {
    static_assert(!Unroll || (Compensate && lanes == 8));
    static_assert(!Grid || !Compensate);
    using Acc = Row<Compensate, false, Grid>;
    constexpr int rows = Compensate ? lanes / 2 : lanes;
    for (std::size_t j = 0; j < panel_cols; j += 2 * lanes) {
        for (std::size_t i = 0; i < p.rows; i += rows) {
            const auto offset = i * nc + j;
            Acc r0, r1;
            [[maybe_unused]] Acc r2, r3, r4, r5, r6, r7;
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
            // An equality exit keeps MSVC from unrolling the AVX2 loop
            // beyond its register budget and spilling the accumulators.
            const auto step = [&](std::size_t k) {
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
            };
            constexpr auto advance = Unroll ? 2u : 1u;
            for (std::size_t k = 0; k != p.depth; k += advance) {
                step(k);
                if constexpr (Unroll) step(k + 1);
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
