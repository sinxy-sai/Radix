#pragma once

#include "../fused_power.hpp"
#include "../dispatch.hpp"
#include "core/backend/simd/double4.hpp"

#include <bit>

namespace radix::backend::avx2 {

// A set bit requests scalar repair for that lane only.
inline unsigned uncertain(const grid::Endpoints<D4>& b) noexcept {
    return _mm256_movemask_pd(_mm256_cmp_pd(b.lower.v, b.upper.v, _CMP_NEQ_UQ));
}

inline D4 gather(const double* table, __m256i i) noexcept {
    return _mm256_i64gather_pd(table, i, 8);
}

// For a rounded step n = 2^Bits*k+i, shift the integer part into
// position to add it directly to the binary64 exponent.
template<unsigned Bits = 5>
struct ExpStep {
    D4 n;
    __m256i i, increment;

    explicit ExpStep(const D4& step) noexcept {
        const D4 encoded = step + math::rounding_bias;
        const auto bits = _mm256_castpd_si256(encoded.v);
        n = encoded - math::rounding_bias;
        i = _mm256_and_si256(bits, _mm256_set1_epi64x((1 << Bits)-1));
        increment = _mm256_slli_epi64(_mm256_xor_si256(bits, i), 52 - Bits);
    }

    // Callers exclude overflow and subnormal scaling. For expm1 near
    // zero the increment itself is zero, preserving subnormals and -0.
    D4 scale(const D4& x) const noexcept {
        return _mm256_castsi256_pd(_mm256_add_epi64(_mm256_castpd_si256(x.v), increment));
    }

    D4 inverse() const noexcept {
        return _mm256_castsi256_pd(_mm256_sub_epi64(_mm256_set1_epi64x(0x3ff0000000000000LL), increment));
    }
};

// Each cell occupies one aligned 16-byte load. The first vector holds
// rows 0 and 2, the second rows 1 and 3, so two unpacks restore lane order.
struct TablePair { D4 head, tail; };

RADIX_KERNEL_INLINE TablePair load_pairs(const double* words, unsigned a, unsigned b,
                                         unsigned c, unsigned d) noexcept {
    const auto even = _mm256_set_m128d(_mm_load_pd(words + c), _mm_load_pd(words + a));
    const auto odd = _mm256_set_m128d(_mm_load_pd(words + d), _mm_load_pd(words + b));
    return {_mm256_unpacklo_pd(even, odd), _mm256_unpackhi_pd(even, odd)};
}

RADIX_KERNEL_INLINE TablePair load_pairs(const double* words, __m256i offsets) noexcept {
    return load_pairs(words, _mm256_extract_epi32(offsets, 0), _mm256_extract_epi32(offsets, 2),
                      _mm256_extract_epi32(offsets, 4), _mm256_extract_epi32(offsets, 6));
}

// For a contiguous binary64 log input the integer loads can issue
// independently of the vector reduction. Only the top ten fraction
// bits contribute to the index, even for a lane due for scalar repair.
RADIX_KERNEL_INLINE TablePair log_pairs(const double* input, __m256i fraction) noexcept {
    const auto* words = grid::log_words.data();
    if (input) {
        const auto offset = [](double x) {
            return static_cast<unsigned>(std::bit_cast<std::uint64_t>(x) >> (grid::log_shift - 1)) & 2046u;
        };
        return load_pairs(words, offset(input[0]), offset(input[1]), offset(input[2]), offset(input[3]));
    }
    const auto i = _mm256_srli_epi64(fraction, grid::log_shift);
    return load_pairs(words, _mm256_slli_epi64(i, 1));
}

// The exponent bits become the low bits of a double in [2^52, 2^52+2048).
// Subtract the bias and 2^52 to convert all four exponents exactly.
template<class Ops, bool Power, bool Fine = Ops::fused>
RADIX_KERNEL_INLINE auto log_positive(const D4& x, const double* input = nullptr) noexcept {
    const auto bits = _mm256_castpd_si256(x.v);
    const auto exponents = _mm256_srli_epi64(bits, 52);
    const auto encoded = _mm256_or_si256(exponents, _mm256_set1_epi64x(0x4330000000000000LL));
    const D4 k = D4{_mm256_castsi256_pd(encoded)} - (0x1p52 + 1023);
    const auto fraction = _mm256_and_si256(bits, _mm256_set1_epi64x(0xfffffffffffffLL));
    constexpr auto one = Fine ? grid::scaled_one : math::scaled_one;
    constexpr auto mask = Fine ? grid::log_mask : math::log_mask;
    const D4 scaled = _mm256_castsi256_pd(_mm256_or_si256(fraction, _mm256_set1_epi64x(one)));
    TablePair cell;
    if constexpr (Fine) {
        cell = log_pairs(input, fraction);
    } else {
        const auto i = _mm256_srli_epi64(fraction, math::log_shift);
        cell = {gather(tables::log_packed, i), gather(tables::log_lo, i)};
    }
    const D4 j = _mm256_andnot_pd(_mm256_castsi256_pd(_mm256_set1_epi64x(mask)), cell.head.v);
    if constexpr (Fine)
        return grid::logarithm<Ops>(k, scaled, j, cell.head - j, cell.tail);
    else
        return math::log_kernel<Ops, Power>(k, scaled, j, cell.head - j, cell.tail);
}

}  // namespace radix::backend::avx2
