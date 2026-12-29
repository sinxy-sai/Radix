#pragma once
#include "cholesky.hpp"
#include "linalg/factorization/residual.hpp"
#include "core/backend/simd/fp64.hpp"
#include "core/backend/simd/transpose4.hpp"
#include <bit>
#include <array>
#include <radix/core/execution.hpp>

namespace radix::linalg::detail {
namespace {
using namespace backend::simd;

constexpr std::size_t max_stripes = 16;
constexpr std::size_t stage_rows = 32;

// The positive shift exceeds the sum of absolute terms by a factor
// of at least eight. Consecutive highs stay in [3B/4,5B/4] so their
// difference is exact. Recover each FMA residual before adding it.
struct Sum {
    V hi, lo;
    RADIX_KERNEL_INLINE void subtract(V a, V b) noexcept {
        const auto h = minus_product(a, b, hi);
        lo = plus(lo, minus_product(a, b, minus(hi, h)));
        hi = h;
    }
};

#ifndef RADIX_SIMD_512
RADIX_KERNEL_INLINE __m256i lane_mask(unsigned mask) noexcept {
    const auto tests = _mm256_set_epi64x(8, 4, 2, 1);
    return _mm256_cmpeq_epi64(tests, _mm256_and_si256(_mm256_set1_epi64x(mask), tests));
}
#endif
struct Panel {
    double* data;
    std::size_t n, first;
    double bias, limit;
    V& largest;

    // Prior rows of this panel are available in the upper triangle.
    // Finish only the lower coordinates required by an uncertain lane.
    RADIX_COLD V refine(V values, unsigned mask, std::size_t k, std::size_t col) const {
        alignas(64) double values_by_column[lanes];
        write(values_by_column, values);
        const auto row = data + k * n;
        do {
            const auto p = std::countr_zero(mask);
            const auto j = col + p;
            const auto other = data + j * n;
            for (auto t = first; t < k; ++t) other[t] = data[t * n + j];
            values_by_column[p] = residual(row[j], {row, k}, {other, k}, true);
            mask &= mask - 1;
        } while (mask);
        return read(values_by_column);
    }

    // Reuse a vector of the transposed factor across four rows. A
    // full AVX2 rectangle instead fits four vectors of a single row.
    // Both forms process the inner dimension in increasing order.
    template <int Width, bool Head = false, bool Tail = false, int Rows = 4>
    bool block(std::size_t col, std::size_t end = 0, std::size_t offset = 0) const {
        const unsigned valid = Tail ? (1u << (end - col)) - 1 : (1u << lanes) - 1;
        const auto load = [valid](const double* p) {
            if constexpr (Tail) {
#ifdef RADIX_SIMD_512
                return _mm512_maskz_loadu_pd(static_cast<__mmask8>(valid), p);
#else
                return _mm256_maskload_pd(p, lane_mask(valid));
#endif
            } else
                return unaligned(p);
        };
        Sum s[Rows][Width];
        const auto start = first + offset;
        auto* const base = data + start * n;
        const V shift = splat(bias);
        for (int i = 0; i < Rows; ++i)
            for (int j = 0; j < Width; ++j) {
                const V x = load(base + i * n + col + j * lanes);
                const V hi = plus(shift, x);
                s[i][j] = {hi, plus(minus(shift, hi), x)};
            }
        for (std::size_t t = 0; t < start; ++t) {
            V b[Width];
            for (int j = 0; j < Width; ++j) b[j] = load(data + t * n + col + j * lanes);
            for (int i = 0; i < Rows; ++i) {
                const V a = splat(base[i * n + t]);
                for (int j = 0; j < Width; ++j) s[i][j].subtract(a, b[j]);
            }
        }

        // The diagonal block supplies the pivots and the six new
        // coefficients for every subsequent block in this panel.
        for (int i = 0; i < Rows; ++i) {
            const auto k = start + i;
            auto* const row = base + i * n;
            const double count = static_cast<double>(k + 1);
            // k+1 low words of size <=2uB, each crossing at most
            // k+1 additions. Include low-word rounding and underflow.
            const V guard = splat(8 * count * count * 0x1p-106 * bias + 0x1p-975);
            for (int j = 0; j < Width; ++j) {
                const auto c = col + lanes * j;
                auto& sum = s[i][j];
                for (int t = 0; t < i; ++t) sum.subtract(splat(row[start + t]), load(base + t * n + c));
                const V main = minus(sum.hi, shift);
                V result = plus(main, minus(sum.lo, guard));
                const V upper = plus(main, plus(sum.lo, guard));
                unsigned mask = Head ? valid << i : valid;
#ifdef RADIX_SIMD_512
                const unsigned retry =
                    _mm512_mask_cmp_pd_mask(static_cast<__mmask8>(mask), result, upper, _CMP_NEQ_UQ);
#else
                const unsigned retry = mask & _mm256_movemask_pd(_mm256_cmp_pd(result, upper, _CMP_NEQ_UQ));
#endif
                if (retry) result = refine(result, retry, k, c);
                if constexpr (Head) {
                    alignas(64) double pivot[lanes];
                    write(pivot, result);
                    if (!(pivot[i] > row[k] * 0x1p-30)) return false;
                    row[k] = std::sqrt(pivot[i]);
                    mask <<= 1;
                }
#ifdef RADIX_SIMD_512
                const auto enabled = static_cast<__mmask8>(mask);
                const V factor = _mm512_maskz_div_pd(enabled, result, splat(row[k]));
                if (_mm512_cmp_pd_mask(absolute(factor), splat(limit), _CMP_NLE_UQ)) return false;
                _mm512_mask_storeu_pd(row + c, enabled, factor);
#else
                const auto enabled = lane_mask(mask);
                const auto x = _mm256_and_pd(_mm256_castsi256_pd(enabled), result);
                const V factor = _mm256_div_pd(x, splat(row[k]));
                if (_mm256_movemask_pd(_mm256_cmp_pd(absolute(factor), splat(limit), _CMP_NLE_UQ)))
                    return false;
                if constexpr (Head || Tail)
                    _mm256_maskstore_pd(row + c, enabled, factor);
                else
                    write_unaligned(row + c, factor);
#endif
                largest = greater(largest, absolute(factor));
                if constexpr (Head)
                    for (int p = i + 1; p < 4; ++p) base[p * n + k] = row[first + p];
            }
        }
        return true;
    }

    bool run(std::size_t begin, std::size_t end) const {
        auto j = begin;
        if (begin == first) {
            if (!block<1, true>(first)) return false;
            j += lanes;
        }
#ifdef RADIX_SIMD_512
        for (; j + 16 <= end; j += 16)
            if (!block<2>(j)) return false;
#else
        for (; j + 16 <= end; j += 16)
            for (int r = 0; r < 4; ++r)
                if (!block<4, false, false, 1>(j, end, r)) return false;
#endif
        for (; j + lanes <= end; j += lanes)
            if (!block<1>(j)) return false;
        if (j < end && !block<1, false, true>(j, end)) return false;

        auto* const base = data + first * n;
        j = std::max(first + 4, begin);
        for (; j + 4 <= end; j += 4) Columns4::load(base + j, n).store(data + j * n + first, n);
        for (; j < end; ++j)
            for (int i = 0; i < 4; ++i) data[j * n + first + i] = base[i * n + j];
        return true;
    }
};

// A stripe reads only preceding columns, the completed diagonal
// block, and its own earlier rows. The transposed writes have
// exactly the same disjoint ownership as the upper triangle.
struct Factor {
    double* data;
    std::size_t n;
    double peak, limit;

    bool stripe(std::size_t from, std::size_t until, std::size_t begin, std::size_t end,
                double& largest) const {
        V bound = splat(largest);
        for (auto k = from; k < until; k += 4) {
            const double v = peak_lane(bound);
            // Up to three new products, each bounded by 4*peak.
            const double bias = 8 * (13 * peak + static_cast<double>(k) * v * v);
            if (!Panel{data, n, k, bias, limit, bound}.run(std::max(k, begin), end)) return false;
        }
        largest = peak_lane(bound);
        return true;
    }

    bool stage(std::size_t first, double& largest, std::size_t workers) const {
        const auto until = first + stage_rows;
        // Give the last diagonal tile a full vector before the split.
        const auto begin = until + lanes - 4;
        if (!stripe(first, until, first, begin, largest)) return false;
        std::array<double, max_stripes> bounds;
        const auto per_worker = (n - begin + workers - 1) / workers;
        const auto width = (per_worker + 15) / 16 * 16;
        const auto tasks = (n - begin + width - 1) / width;
        execution::parallel_for(tasks, workers, [&](std::size_t i) {
            double bound = largest;
            const auto j = begin + i * width;
            bounds[i] = stripe(first, until, j, std::min(j + width, n), bound) ? bound : -1.;
        });
        for (std::size_t i = 0; i < tasks; ++i) {
            if (bounds[i] < 0.) return false;
            largest = std::max(largest, bounds[i]);
        }
        return true;
    }
};
} // namespace

#ifdef RADIX_SIMD_512
std::size_t cholesky512(double* data, std::size_t n, double peak) {
#else
std::size_t cholesky256(double* data, std::size_t n, double peak) {
#endif
    const Factor factor{data, n, peak, 2 * std::sqrt(peak)};
    std::size_t first = 0;
    double largest = 0.;
    // Amortize team startup and keep narrow trailing panels local.
    const auto limit = n >= 384 ? std::min(max_stripes, execution::thread_limit()) : 1;
    while (first + stage_rows + 128 <= n && limit > 1) {
        const auto workers = std::min(limit, (n - first - stage_rows) / 48);
        if (!factor.stage(first, largest, workers)) return first;
        first += stage_rows;
    }
    for (; first + lanes <= n; first += 4)
        if (!factor.stripe(first, first + 4, first, n, largest)) break;
    return first;
}
} // namespace radix::linalg::detail
