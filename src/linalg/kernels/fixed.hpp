#pragma once

#include "gemm.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <immintrin.h>

namespace radix::linalg::detail::simd {

#ifdef RADIX_HAS_VNNI
void fixed512(const Block&) noexcept;
#endif

struct FixedGrid {
    std::size_t depth{};
    double lhs{}, rhs{};

    static FixedGrid make(int p, int q) noexcept {
        // Both inputs have been checked in full. With p,q <= 15
        // the signed conversions (including packs_epi32) are exact.
        // |a| < 2^p and |b| < 2^q. Even for all equal signs the
        // integer partial sums have magnitude strictly below 2^31.
        return {std::size_t{1} << std::min(8, 31 - p - q), std::scalbn(1., p), std::scalbn(1., q)};
    }

    // Store packed coefficients in the leading bytes of the same panel.
    // The scales used on output also undo the conversion to integers.
    // A rows are padded to eight entries and the last odd B row
    // is paired with a zero row. Each store follows both source loads.
    void rows(double* a, std::size_t stride, std::size_t k, double* scales) const noexcept {
        const auto factor = _mm256_set1_pd(lhs);
        for (std::size_t i = 0; i < 8; ++i, a += stride) {
            scales[i] /= lhs;
            for (std::size_t j = 0; j < k; j += 8) {
                const auto x = _mm256_cvtpd_epi32(_mm256_mul_pd(_mm256_load_pd(a + j), factor));
                const auto y = _mm256_cvtpd_epi32(_mm256_mul_pd(_mm256_load_pd(a + j + 4), factor));
                const auto packed = _mm_packs_epi32(x, y);
                std::memcpy(a + j / 4, &packed, sizeof(packed));
            }
        }
    }

    void columns(double* b, std::size_t k, double* scales) const noexcept {
        const auto factor = _mm256_set1_pd(rhs);
        for (std::size_t j = 0; j < panel_cols; ++j) scales[j] /= rhs;
        for (std::size_t t = 0; t < k; t += 2) {
            auto* row = b + t * panel_cols;
            for (std::size_t j = 0; j < panel_cols; j += 4) {
                const auto x = _mm256_cvtpd_epi32(_mm256_mul_pd(_mm256_load_pd(row + j), factor));
                const auto y = t + 1 < k
                    ? _mm256_cvtpd_epi32(_mm256_mul_pd(_mm256_load_pd(row + panel_cols + j), factor))
                    : _mm_setzero_si128();
                const auto packed = _mm_blend_epi16(x, _mm_slli_epi32(y, 16), 0xaa);
                std::memcpy(b + t * panel_cols / 4 + j / 2, &packed, sizeof(packed));
            }
        }
    }
};

}  // namespace radix::linalg::detail::simd
