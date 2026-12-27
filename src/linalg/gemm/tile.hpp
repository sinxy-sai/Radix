#pragma once

#include "policy.hpp"
#include "linalg/kernels/dispatch.hpp"
#include "core/backend/simd/features.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <immintrin.h>

namespace radix::linalg::detail::simd {
namespace {

template <Real T, bool Scaled = false>
void finish(const Operand<T>& a, const Operand<T>& b, std::span<T> result, std::size_t row, std::size_t col,
            std::size_t width, const double* h, const double* l, Guard guard, double row_scale = 1.,
            const double* col_scales = nullptr) {
    T* out = result.data() + row * b.cols() + col;
    const auto replay = [&](std::size_t j) {
        return products<T>(a.cols(), [&](std::size_t k) { return std::pair{a(row, k), b(k, col + j)}; });
    };
    if constexpr (std::same_as<T, float>) {
#ifdef RADIX_HAS_AVX512
        if (width % 8 == 0 && backend::use_avx512()) {
            auto bits = narrow512(h, out, width, guard.bound);
            while (bits) {
                const auto j = std::countr_zero(bits);
                out[j] = replay(j);
                bits &= bits - 1;
            }
            return;
        }
#endif
        const auto radius = _mm256_set1_pd(guard.bound);
        std::size_t j = 0;
        for (; j + 4 <= width; j += 4) {
            const auto v = _mm256_load_pd(h + j);
            const auto lower = _mm256_cvtpd_ps(_mm256_sub_pd(v, radius));
            const auto upper = _mm256_cvtpd_ps(_mm256_add_pd(v, radius));
            const auto equal = _mm_cmpeq_epi32(_mm_castps_si128(lower), _mm_castps_si128(upper));
            unsigned mask = unsigned(_mm_movemask_ps(_mm_castsi128_ps(equal))) ^ 15u;
            _mm_storeu_ps(out + j, lower);
            while (mask) {
                const auto index = j + std::countr_zero(mask);
                out[index] = replay(index);
                mask &= mask - 1;
            }
        }
        for (; j < width; ++j) {
            const auto lo = static_cast<float>(h[j] - guard.bound);
            const auto hi = static_cast<float>(h[j] + guard.bound);
            out[j] = std::bit_cast<std::uint32_t>(lo) == std::bit_cast<std::uint32_t>(hi) ? lo : replay(j);
        }
    } else {
#ifdef RADIX_HAS_AVX512
        if constexpr (!Scaled) {
            static_assert(nc <= 64);
            if (width % 8 == 0 && backend::use_avx512()) {
                auto bits = finish512(h, l, out, width, guard.bias, guard.bound);
                while (bits) {
                    const auto j = std::countr_zero(bits);
                    out[j] = replay(j);
                    bits &= bits - 1;
                }
                return;
            }
        }
#endif
        const auto sign = _mm256_set1_pd(-0.);
        const auto bias = _mm256_set1_pd(guard.bias), bound = _mm256_set1_pd(guard.bound);
        std::size_t j = 0;
        for (; j + 4 <= width; j += 4) {
            // FastTwoSum works even at cancellation: a0 is an exact
            // multiple of the bias spacing, coarser than any possible
            // low part. If |a0| < |a1|, opposite signs add exactly, and
            // for equal signs v - a0 is exact on v's grid.
            const auto a0 = _mm256_sub_pd(_mm256_load_pd(h + j), bias);
            const auto a1 = _mm256_load_pd(l + j);
            const auto v = _mm256_add_pd(a0, a1);
            const auto d = _mm256_sub_pd(v, a0);
            const auto err = _mm256_sub_pd(a1, d);
            const auto mag = _mm256_andnot_pd(sign, v);
            const auto bits = _mm256_castpd_si256(mag);
            const auto nonzero = _mm256_cmpgt_epi64(bits, _mm256_setzero_si256());
            const auto prev = _mm256_castsi256_pd(_mm256_add_epi64(bits, nonzero));
            const auto half = _mm256_mul_pd(_mm256_sub_pd(mag, prev), _mm256_set1_pd(0.5));
            const auto radius = _mm256_add_pd(_mm256_andnot_pd(sign, err), bound);
            const auto safe = _mm256_cmp_pd(radius, half, _CMP_LT_OQ);
            unsigned mask = unsigned(_mm256_movemask_pd(safe)) ^ 15u;
            if constexpr (Scaled) {
                // The normalized guard excludes magnitudes below 2^-53.
                // Combined shifts are in [-898,902], hence these accepted
                // results stay normal. Replay always uses original inputs.
                const auto factor = _mm256_mul_pd(_mm256_set1_pd(row_scale), _mm256_load_pd(col_scales + j));
                _mm256_storeu_pd(out + j, _mm256_mul_pd(v, factor));
            } else {
                _mm256_storeu_pd(out + j, v);
            }
            while (mask) {
                const auto index = j + std::countr_zero(mask);
                out[index] = replay(index);
                mask &= mask - 1;
            }
        }
        for (; j < width; ++j) {
            const auto value = backend::math::fast_sum(h[j] - guard.bias, l[j]);
            const auto magnitude = std::abs(value.hi);
            if (magnitude != 0) {
                const auto prev = std::bit_cast<double>(std::bit_cast<std::uint64_t>(magnitude) - 1);
                if (std::abs(value.lo) + guard.bound < (magnitude - prev) * 0.5) {
                    if constexpr (Scaled)
                        out[j] = value.hi * (row_scale * col_scales[j]);
                    else
                        out[j] = value.hi;
                    continue;
                }
            }
            out[j] = replay(j);
        }
    }
}

template <Real T>
void compute_tile(const PackedPanels<T>& p, const ProductPolicy<T>& policy, std::span<T> result, Tile tile,
                  Method method) {
    alignas(64) double high[mc * nc], low[mc * nc];
    const auto [r, c, rows, cols] = tile;
    const auto row = p.first_row + r, col = p.first_col + c;
    const auto k = p.k, stride = p.stride;
    const auto* left = p.input + r * stride;
    const auto* right = p.right + c * k;
    const auto factor_row = r, factor_col = p.padded_m + c;
    const bool exact_grid = method == Method::exact;
    const bool paired = method == Method::paired;
    const auto kernel =
        (exact_grid || method == Method::blocks) ? policy.direct : (paired ? policy.paired : policy.regular);
    const auto guard = paired ? p.pairs.guard : policy.guard;
    const auto& fixed = policy.fixed;
    const auto* scales = policy.scales;
    // Keep a 16 KiB slice of B hot across the row microkernels. A paired
    // kernel resumes from both accumulators, with no change of summation
    // order or additional correction at an even slice boundary.
    constexpr std::size_t pair_depth = 16 * 1024 / (panel_cols * sizeof(double));
    static_assert(pair_depth % 2 == 0);
    const auto depth = fixed.depth              ? fixed.depth
                       : std::same_as<T, float> ? single_depth
                       : paired && k >= 1024    ? pair_depth
                       : exact_grid             ? kc
                                                : guard.depth;
    const bool merge = std::same_as<T, double> && !paired && !exact_grid && depth < k;
    const auto limit = fixed.depth ? round_up(k, 2) : k;
    const auto digit_scale = static_cast<double>(1 << (fixed.left_shift + fixed.right_shift));
    static_assert(kc % 2 == 0);
    if constexpr (std::same_as<T, double>) {
        if (paired) p.pairs.seed(high, low, factor_row, factor_col, rows, cols);
    }
    for (std::size_t start = 0; start < limit; start += depth) {
        const auto n = std::min(depth, limit - start);
        // Four single-digit or two double-digit coefficients per double.
        const auto lhs = fixed.depth ? start / (fixed.left_shift ? 2 : 4) : start;
        const auto rhs = fixed.depth ? start / (fixed.right_shift ? 2 : 4) : start;
        for (std::size_t j = 0; j < cols; j += panel_cols) {
            kernel({left + lhs, right + j * k + rhs * panel_cols, high + j, low + j, stride, rows, n,
                    merge ? guard.local_bias : guard.bias, start == 0 && !paired, merge ? guard.bias : 0.,
                    digit_scale});
        }
    }
    for (std::size_t i = 0; i < rows; ++i) {
        if (exact_grid || policy.exact_parts) {
            T* out = result.data() + (row + i) * p.b.cols() + col;
            // Both components are exact on the input product grid.
            // Removing the global bias is exact. Round their sum once.
            if (!exact_grid) {
                for (std::size_t j = 0; j < cols; ++j)
                    high[i * nc + j] = (high[i * nc + j] - guard.bias) + low[i * nc + j];
            }
            if (scales) {
                for (std::size_t j = 0; j < cols; ++j)
                    out[j] =
                        static_cast<T>(high[i * nc + j] * (scales[factor_row + i] * scales[factor_col + j]));
            } else {
                for (std::size_t j = 0; j < cols; ++j) out[j] = static_cast<T>(high[i * nc + j]);
            }
            continue;
        }
        if (scales) {
            finish<T, true>(p.a, p.b, result, row + i, col, cols, high + i * nc, low + i * nc, guard,
                            scales[factor_row + i], scales + factor_col);
        } else {
            finish(p.a, p.b, result, row + i, col, cols, high + i * nc, low + i * nc, guard);
        }
    }
}

} // namespace
} // namespace radix::linalg::detail::simd
