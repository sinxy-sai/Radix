#pragma once

#include "panel.hpp"
#include "core/compiler.hpp"
#include <radix/core/types.hpp>

#include <algorithm>
#include <cmath>
#include <immintrin.h>
#include <limits>

namespace radix::linalg::detail::simd {

// Convert a row or row fragment once, detecting NaNs before max can hide
// them. All panel storage is private to this call and shared read-only
// across the output tiles after the packing barrier.
struct Range {
    double lo{}, hi{};
    PanelGrid grid{};
    double row_sum{};

    double magnitude() const noexcept { return std::max(-lo, hi); }
};

struct Peak {
    __m256d minimum{}, maximum{}, nan{};
    double row_sum{};

    RADIX_KERNEL_INLINE void observe(__m256d x) noexcept {
        nan = _mm256_or_pd(nan, _mm256_cmp_pd(x, x, _CMP_UNORD_Q));
        minimum = _mm256_min_pd(minimum, x);
        maximum = _mm256_max_pd(maximum, x);
    }

    template <bool Row = false, bool Strided = false, Real T>
    void copy(double* dst, const T* src, std::size_t count, std::ptrdiff_t step = 1) noexcept {
        constexpr bool measure = Row && std::same_as<T, float>;
        [[maybe_unused]] __m256d sum{};
        std::size_t i = 0;
        for (; i + 4 <= count; i += 4) {
            __m256d x;
            if constexpr (Strided) {
                const auto* v = src + static_cast<std::ptrdiff_t>(i) * step;
                x = _mm256_setr_pd(v[0], v[step], v[2 * step], v[3 * step]);
            } else if constexpr (std::same_as<T, float>)
                x = _mm256_cvtps_pd(_mm_loadu_ps(src + i));
            else
                x = _mm256_loadu_pd(src + i);
            _mm256_storeu_pd(dst + i, x);
            if constexpr (measure) sum = _mm256_add_pd(sum, _mm256_andnot_pd(_mm256_set1_pd(-0.), x));
            observe(x);
        }
        [[maybe_unused]] double total = 0.;
        if constexpr (measure) {
            const auto pair = _mm_add_pd(_mm256_castpd256_pd128(sum), _mm256_extractf128_pd(sum, 1));
            total = _mm_cvtsd_f64(_mm_add_sd(pair, _mm_unpackhi_pd(pair, pair)));
        }
        for (; i < count; ++i) {
            dst[i] = src[static_cast<std::ptrdiff_t>(i) * (Strided ? step : 1)];
            if constexpr (measure) total += std::abs(dst[i]);
            if (!std::isfinite(dst[i])) nan = _mm256_set1_pd(-1.);
            minimum = _mm256_min_pd(minimum, _mm256_set1_pd(dst[i]));
            maximum = _mm256_max_pd(maximum, _mm256_set1_pd(dst[i]));
        }
        if constexpr (measure) row_sum = std::max(row_sum, total);
    }

    // Four contiguous source columns become four contiguous packed rows.
    // Work in registers so the caller never allocates a transposed matrix.
    template <bool Row, Real T>
    void transpose(double* dst, std::size_t stride, const T* src, std::ptrdiff_t step, std::size_t rows,
                   std::size_t cols) noexcept {
        constexpr bool measure = Row && std::same_as<T, float>;
        std::size_t i = 0;
        for (; i + 4 <= rows; i += 4) {
            const auto read = [&](std::size_t j) {
                const auto* p = src + i + static_cast<std::ptrdiff_t>(j) * step;
                if constexpr (std::same_as<T, float>)
                    return _mm256_cvtps_pd(_mm_loadu_ps(p));
                else
                    return _mm256_loadu_pd(p);
            };
            [[maybe_unused]] auto total = _mm256_setzero_pd();
            const auto track = [&](__m256d v) {
                observe(v);
                if constexpr (measure) total = _mm256_add_pd(total, _mm256_andnot_pd(_mm256_set1_pd(-0.), v));
            };
            auto* out = dst + i * stride;
            std::size_t j = 0;
            for (; j + 4 <= cols; j += 4) {
                const auto x = read(j), y = read(j + 1), z = read(j + 2), w = read(j + 3);
                track(x);
                track(y);
                track(z);
                track(w);
                const auto a = _mm256_unpacklo_pd(x, y), b = _mm256_unpackhi_pd(x, y);
                const auto c = _mm256_unpacklo_pd(z, w), d = _mm256_unpackhi_pd(z, w);
                _mm256_storeu_pd(out + j, _mm256_permute2f128_pd(a, c, 0x20));
                _mm256_storeu_pd(out + stride + j, _mm256_permute2f128_pd(b, d, 0x20));
                _mm256_storeu_pd(out + 2 * stride + j, _mm256_permute2f128_pd(a, c, 0x31));
                _mm256_storeu_pd(out + 3 * stride + j, _mm256_permute2f128_pd(b, d, 0x31));
            }
            for (; j < cols; ++j) {
                const auto v = read(j);
                track(v);
                alignas(32) double values[4];
                _mm256_store_pd(values, v);
                for (std::size_t r = 0; r < 4; ++r) out[r * stride + j] = values[r];
            }
            if constexpr (measure) {
                alignas(32) double sums[4];
                _mm256_store_pd(sums, total);
                row_sum = std::max(row_sum, *std::max_element(sums, sums + 4));
            }
        }
        for (; i < rows; ++i) copy<Row, true>(dst + i * stride, src + i, cols, step);
    }

    Range range() const noexcept {
        if (_mm256_movemask_pd(nan)) return {0, std::numeric_limits<double>::infinity()};
        alignas(32) double lo[4], hi[4];
        _mm256_store_pd(lo, minimum);
        _mm256_store_pd(hi, maximum);
        return {*std::min_element(lo, lo + 4), *std::max_element(hi, hi + 4), {}, row_sum};
    }
};

inline Range bounds(const Range* begin, const Range* end) noexcept {
    Range result{};
    for (auto p = begin; p != end; ++p) {
        result.lo = std::min(result.lo, p->lo);
        result.hi = std::max(result.hi, p->hi);
        result.grid.merge(p->grid);
        result.row_sum = std::max(result.row_sum, p->row_sum);
    }
    return result;
}

} // namespace radix::linalg::detail::simd
