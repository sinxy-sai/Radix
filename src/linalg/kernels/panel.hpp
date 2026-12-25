#pragma once

#include "gemm.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <immintrin.h>

namespace radix::linalg::detail::simd {

// Grid-eligible binary64 panels share |x| < 1 after normalization.
// A grid with p fractional bits bounds every coefficient by 2^p.
// Keep separate proofs for signed and one-sided differences.
struct PanelGrid {
    static constexpr unsigned mixed = 1, positive = 2, negative = 4;
    static constexpr int full = 54;  // not on a provable grid
    int bits{};
    unsigned mask = mixed | positive | negative;
    bool scaled{};
    int headroom{};  // unscaled general panels may have a peak up to 2^headroom

    void merge(PanelGrid g) noexcept {
        bits = std::max(bits, g.bits);
        mask &= g.mask;
        scaled |= g.scaled;
        headroom = std::max(headroom, g.headroom);
    }
};

namespace panel {

// Borrowed rows cannot be scaled or padded in place. Require every
// element to fit the signed 52-bit grid before using shared factors.
inline bool unit_grid(const double* a, std::size_t k) noexcept {
    const auto one = _mm256_set1_pd(1.);
    auto valid = _mm256_set1_epi64x(-1);
    for (std::size_t j = 0; j < k; j += 4) {
        const auto x = _mm256_andnot_pd(_mm256_set1_pd(-0.), _mm256_loadu_pd(a + j));
        const auto y = _mm256_sub_pd(_mm256_add_pd(one, x), one);
        const auto ok = _mm256_and_pd(_mm256_cmp_pd(x, one, _CMP_LT_OQ),
                                     _mm256_cmp_pd(x, y, _CMP_EQ_OQ));
        valid = _mm256_and_si256(valid, _mm256_castpd_si256(ok));
    }
    return _mm256_movemask_pd(_mm256_castsi256_pd(valid)) == 15;
}

// For a coarse grid, the fraction of 1+|x| is exactly |x|*2^52
// interpreted as an integer. OR preserves the least occupied bit across
// the whole panel. A one-sided panel may use one more bit: check the
// spacing below 1 instead. Neither check accepts a rounded input.
inline int precision(const double* p, std::size_t rows, std::size_t cols,
                     std::size_t stride, bool one_sided) noexcept {
    const auto one = _mm256_set1_pd(1.);
    auto used = _mm256_setzero_pd();
    bool fine = false;
    for (std::size_t i = 0; i < rows; ++i) {
        const auto* row = p + i * stride;
        for (std::size_t j = 0; j < cols; j += 4) {
            const auto x = _mm256_andnot_pd(_mm256_set1_pd(-0.), _mm256_load_pd(row + j));
            if (!fine) {
                const auto y = _mm256_add_pd(one, x);
                const auto same = _mm256_cmp_pd(_mm256_sub_pd(y, one), x, _CMP_EQ_OQ);
                if (_mm256_movemask_pd(same) == 15) {
                    used = _mm256_or_pd(used, y);
                    continue;
                }
                if (!one_sided) return PanelGrid::full;
                fine = true;
            }
            const auto diff = _mm256_sub_pd(one, _mm256_sub_pd(one, x));
            if (_mm256_movemask_pd(_mm256_cmp_pd(diff, x, _CMP_NEQ_UQ))) return PanelGrid::full;
        }
    }
    if (fine) return 53;
    alignas(32) std::uint64_t u[4];
    _mm256_store_si256(reinterpret_cast<__m256i*>(u), _mm256_castpd_si256(used));
    const auto bits = u[0] | u[1] | u[2] | u[3];
    return 52 - std::min(52, std::countr_zero(bits));
}

// The slab rejects nonfinite values and peaks above 2^450. Clamp the
// lower exponent so a row of tiny values cannot overflow the inverse.
inline double scale(double peak) noexcept {
    if (peak == 0) return 1.;
    const auto exponent = std::bit_cast<std::uint64_t>(peak) >> 52;
    constexpr std::uint64_t min_scale = 1023 - 449;
    return std::bit_cast<double>(std::max(min_scale, exponent + 1) << 52);
}

inline void normalize(double* p, __m256d up, __m256d down, __m256d& lost) noexcept {
    const auto x = _mm256_load_pd(p);
    const auto y = _mm256_mul_pd(x, down);
    lost = _mm256_or_pd(lost, _mm256_cmp_pd(_mm256_mul_pd(y, up), x, _CMP_NEQ_UQ));
    _mm256_store_pd(p, y);
}

inline bool rows(double* a, std::size_t stride, std::size_t padded_k, double* scales) noexcept {
    auto lost = _mm256_setzero_pd();
    for (std::size_t i = 0; i < 8; ++i, a += stride) {
        auto peak = _mm256_setzero_pd();
        for (std::size_t j = 0; j < padded_k; j += 4)
            peak = _mm256_max_pd(peak, _mm256_andnot_pd(_mm256_set1_pd(-0.), _mm256_load_pd(a + j)));
        alignas(32) double tmp[4];
        _mm256_store_pd(tmp, peak);
        const auto s = scale(*std::max_element(tmp, tmp + 4));
        scales[i] = s;
        if (s == 1.) continue;
        const auto up = _mm256_set1_pd(s), down = _mm256_set1_pd(1. / s);
        for (std::size_t j = 0; j < padded_k; j += 4)
            normalize(a + j, up, down, lost);
    }
    return !_mm256_movemask_pd(lost);
}

inline bool columns(double* b, std::size_t k, double* scales) noexcept {
    auto lost = _mm256_setzero_pd();
    for (std::size_t j = 0; j < panel_cols; j += 4) {
        auto peak = _mm256_setzero_pd();
        for (std::size_t t = 0; t < k; ++t) {
            const auto x = _mm256_load_pd(b + t * panel_cols + j);
            peak = _mm256_max_pd(peak, _mm256_andnot_pd(_mm256_set1_pd(-0.), x));
        }
        _mm256_store_pd(scales + j, peak);
        for (std::size_t c = j; c < j + 4; ++c) scales[c] = scale(scales[c]);
        const auto up = _mm256_load_pd(scales + j);
        const auto down = _mm256_div_pd(_mm256_set1_pd(1.), up);
        for (std::size_t t = 0; t < k; ++t)
            normalize(b + t * panel_cols + j, up, down, lost);
    }
    return !_mm256_movemask_pd(lost);
}

// A short sample along one row or column can rule out pairing. A
// coefficient which fails even the finest grid for this prefix cannot
// pass after the peak increases. Never accept a grid from just a sample.
inline bool irregular(const double* p, bool left) noexcept {
    const auto sign = _mm256_set1_pd(-0.);
    const auto x = left ? _mm256_loadu_pd(p)
                        : _mm256_set_pd(p[3 * panel_cols], p[2 * panel_cols], p[panel_cols], p[0]);
    const auto mag = _mm256_andnot_pd(sign, x);
    alignas(32) double values[4];
    _mm256_store_pd(values, mag);
    const auto s = _mm256_set1_pd(scale(*std::max_element(values, values + 4)));
    const auto rounded = _mm256_sub_pd(s, _mm256_sub_pd(s, mag));
    return _mm256_movemask_pd(_mm256_cmp_pd(rounded, mag, _CMP_NEQ_UQ)) != 0;
}

// One packing job owns eight rows of A or sixteen columns of B.
// A failed round trip (possible at subnormal limits) requests replay
// from the original matrices, never from the partially scaled workspace.
inline bool prepare(double* data, double* scales, std::size_t k, std::size_t stride,
                    double lo, double hi, PanelGrid& grid) noexcept {
    const bool left = stride != 0;
    const auto height = left ? 8u : 1u;
    const auto width = left ? (k + 3) / 4 * 4 : k * panel_cols;
    const auto count = left ? 8u : panel_cols;
    const auto peak = std::max(-lo, hi);
    if (peak > 0x1p450) return false;
    const unsigned sign = (lo == 0 ? PanelGrid::positive : 0) | (hi == 0 ? PanelGrid::negative : 0);
    if (peak >= 0.5 && peak < 16. &&
        (irregular(data, left) || irregular(data + (left ? 4 : 4 * panel_cols), left))) {
        grid.bits = PanelGrid::full;
        grid.mask = 0;
        grid.headroom = std::ilogb(peak) + 1;
        std::fill_n(scales, count, 1.);
        return true;
    }
    // Common unscaled inputs need only one scan and no extra stores.
    if ((peak >= 0.5 && peak < 1.) || peak == 0.) {
        grid.bits = precision(data, height, width, stride, sign != 0);
        if (grid.bits <= 53) {
            std::fill_n(scales, count, 1.);
            grid.mask = sign | (grid.bits <= 52 ? PanelGrid::mixed : 0);
            return true;
        }
    }
    if (left ? !rows(data, stride, width, scales) : !columns(data, k, scales)) return false;
    grid.scaled = true;
    grid.bits = precision(data, height, width, stride, sign != 0);
    grid.mask = grid.bits <= 53 ? sign | (grid.bits <= 52 ? PanelGrid::mixed : 0) : 0;
    return true;
}

}  // namespace panel
}  // namespace radix::linalg::detail::simd
