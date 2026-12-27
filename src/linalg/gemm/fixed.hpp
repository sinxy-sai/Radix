#pragma once

#include "gemm.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <immintrin.h>

namespace radix::linalg::detail::simd {

#ifdef RADIX_HAS_VNNI
void fixed512(const Block&) noexcept;
void fixed_left512(const Block&) noexcept;
void fixed_right512(const Block&) noexcept;
#endif

struct FixedGrid {
    std::size_t depth{};
    double lhs{}, rhs{};
    int left_shift{}, right_shift{};

    static FixedGrid make(int p, int q) noexcept {
        // Split at most one operand. The low digit is nonnegative,
        // the high digit uses a sign-extending shift. Its absolute
        // value may reach 2^15, but only on the negative side.
        if (std::min(p, q) > 15 || std::max(p, q) > 30) return {};
        const bool split = std::max(p, q) > 15 || p + q > 27;
        const int u = split && p > q ? p / 2 : 0;
        const int v = split && q >= p ? q / 2 : 0;
        const int width = p + q - u - v;
        // The unsplit operand is strictly below its power-of-two
        // bound. Every prefix of both signed accumulators fits int32.
        if (width > 27) return {};
        return {std::size_t{1} << std::min(8, 31 - width),
                std::scalbn(1., p), std::scalbn(1., q), u, v};
    }

    // Store packed coefficients in the leading bytes of the same panel.
    // The scales used on output also undo the conversion to integers.
    // A rows are padded to eight entries and the last odd B row
    // is paired with a zero row. Each store follows both source loads.
    void rows(double* a, std::size_t stride, std::size_t k, double* scales) const noexcept {
        const auto factor = _mm256_set1_pd(lhs);
        const auto mask = _mm_set1_epi32((1 << left_shift) - 1);
        const auto shift = _mm_cvtsi32_si128(left_shift);
        for (std::size_t i = 0; i < 8; ++i, a += stride) {
            scales[i] /= lhs;
            for (std::size_t j = 0; j < k; j += 8) {
                const auto x = _mm256_cvtpd_epi32(_mm256_mul_pd(_mm256_load_pd(a + j), factor));
                const auto y = _mm256_cvtpd_epi32(_mm256_mul_pd(_mm256_load_pd(a + j + 4), factor));
                if (left_shift) {
                    const auto lo = _mm_packs_epi32(_mm_and_si128(x, mask), _mm_and_si128(y, mask));
                    const auto hi = _mm_packs_epi32(_mm_sra_epi32(x, shift), _mm_sra_epi32(y, shift));
                    const auto first = _mm_unpacklo_epi32(lo, hi), last = _mm_unpackhi_epi32(lo, hi);
                    std::memcpy(a + j / 2, &first, sizeof(first));
                    std::memcpy(a + j / 2 + 2, &last, sizeof(last));
                } else {
                    const auto packed = _mm_packs_epi32(x, y);
                    std::memcpy(a + j / 4, &packed, sizeof(packed));
                }
            }
        }
    }

    void columns(double* b, std::size_t k, double* scales) const noexcept {
        const auto factor = _mm256_set1_pd(rhs);
        const auto mask = _mm_set1_epi32((1 << right_shift) - 1);
        const auto shift = _mm_cvtsi32_si128(right_shift);
        const auto interleave = [](__m128i x, __m128i y) {
            return _mm_blend_epi16(x, _mm_slli_epi32(y, 16), 0xaa);
        };
        for (std::size_t j = 0; j < panel_cols; ++j) scales[j] /= rhs;
        for (std::size_t t = 0; t < k; t += 2) {
            auto* row = b + t * panel_cols;
            auto* dst = b + t * panel_cols / (right_shift ? 2 : 4);
            __m128i upper[panel_cols / 4];
            for (std::size_t j = 0; j < panel_cols; j += 4) {
                const auto x = _mm256_cvtpd_epi32(_mm256_mul_pd(_mm256_load_pd(row + j), factor));
                const auto y = t + 1 < k
                    ? _mm256_cvtpd_epi32(_mm256_mul_pd(_mm256_load_pd(row + panel_cols + j), factor))
                    : _mm_setzero_si128();
                const auto packed = interleave(x, y);
                if (right_shift) {
                    upper[j / 4] = interleave(_mm_sra_epi32(x, shift), _mm_sra_epi32(y, shift));
                    const auto lo = _mm_and_si128(packed, interleave(mask, mask));
                    std::memcpy(dst + j / 2, &lo, sizeof(lo));
                } else {
                    std::memcpy(dst + j / 2, &packed, sizeof(packed));
                }
            }
            // The first packed vector overlaps the source. Defer the
            // second store until the last source column has been read.
            if (right_shift) std::memcpy(dst + panel_cols / 2, upper, sizeof(upper));
        }
    }
};

}  // namespace radix::linalg::detail::simd
