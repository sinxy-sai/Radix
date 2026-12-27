#pragma once

#include "../avx2/table.hpp"

namespace radix::backend::avx2 {

// A binary32 input has only 23 stored fraction bits. Extract its index
// before widening, then evaluate in binary64 and test binary32 endpoints.
// The split table also keeps both base words zero in the cells around 1.
// The table remainder is at most 0.0012, the direct remainder at most 1/256.
// Separate bounds avoid unnecessary scalar repairs after table reduction.
inline constexpr double float_log_guard = 0x1p-44;
inline constexpr double float_log_direct_guard = 0x1p-41;

template<class Ops, class V>
RADIX_KERNEL_INLINE V float_log_value(V r, V base, V tail) noexcept {
    const V r2 = r*r;
    const V a = Ops::madd(r, V{1./3}, V{-1./2});
    const V b = Ops::madd(r, V{1./5}, V{-1./4});
    return (base + r) + Ops::madd(r2, Ops::madd(r2, b, a), tail);
}

// Shift [min normal, +inf) into [INT32_MIN, -0x01000000).
RADIX_KERNEL_INLINE __m128i positive_normals(__m128i bits) noexcept {
    return _mm_cmpgt_epi32(_mm_set1_epi32(-0x01000000), _mm_add_epi32(bits, _mm_set1_epi32(0x7f800000)));
}

template<int N>
RADIX_KERNEL_INLINE unsigned store_float_log(__m128 value, __m128 ok, float* out) noexcept {
    if constexpr (N == 4) {
        _mm_storeu_ps(out, value);
    } else {
        _mm_storeu_si64(out, _mm_castps_si128(value));
        if constexpr (N == 3) _mm_store_ss(out + 2, _mm_movehl_ps(value, value));
    }
    return ~_mm_movemask_ps(ok) & ((1u << N) - 1);
}

struct FloatLogResult { __m128 value, equal; };

RADIX_KERNEL_INLINE FloatLogResult round_float_log(D4 y, double guard = float_log_guard) noexcept {
    const auto lower = _mm256_cvtpd_ps((y * (1. - guard)).v);
    const auto upper = _mm256_cvtpd_ps((y * (1. + guard)).v);
    return {lower, _mm_cmpeq_ps(lower, upper)};
}

template<class Ops, int N>
RADIX_KERNEL_INLINE unsigned direct_float_log(__m128 input, float* out) noexcept {
    const auto d = _mm_sub_ps(input, _mm_set1_ps(1.f));
    const D4 r = _mm256_cvtps_pd(d);
    const auto result = round_float_log(float_log_value<Ops>(r, D4{0.}, D4{0.}), float_log_direct_guard);
    return store_float_log<N>(result.value, result.equal, out);
}

// Integer ordering on the positive interval excludes subnormals and NaNs
// before subtraction, even when the group contains exceptional values.
template<int N = 4>
RADIX_KERNEL_INLINE bool near_one(__m128i bits) noexcept {
    constexpr int lo = std::bit_cast<int>(1.f - static_cast<float>(grid::direct_limit));
    constexpr int hi = std::bit_cast<int>(1.f + static_cast<float>(grid::direct_limit));
    const auto near = _mm_and_si128(_mm_cmpgt_epi32(bits, _mm_set1_epi32(lo - 1)),
                                    _mm_cmpgt_epi32(_mm_set1_epi32(hi + 1), bits));
    return _mm_movemask_ps(_mm_castsi128_ps(near)) == ((1 << N) - 1);
}

template<class Ops>
RADIX_KERNEL_INLINE D4 float_log_table(__m128i bits, __m128i bias, TablePair cell) noexcept {
    const auto frac = _mm_and_si128(bits, _mm_set1_epi32(0x7fffff));
    const auto scaled = _mm_or_si128(frac, _mm_set1_epi32((127 - 10) << 23));
    const D4 m = _mm256_cvtps_pd(_mm_castsi128_ps(scaled));
    const D4 k = _mm256_cvtepi32_pd(_mm_sub_epi32(_mm_srli_epi32(bits, 23), bias));
    const D4 j = _mm256_andnot_pd(_mm256_castsi256_pd(_mm256_set1_epi64x(grid::log_mask)), cell.head.v);
    const D4 base = Ops::madd(k, D4{grid::high}, cell.head-j);
    const D4 tail = Ops::madd(k, D4{grid::low}, cell.tail);
    const D4 r = Ops::madd(m, j, D4{-1.});
    return float_log_value<Ops>(r, base, tail);
}

// Handle only mixed groups here. A positive subnormal is f * 2^-149,
// where the fraction f is exactly representable as a binary32 integer.
template<class Ops, int N>
RADIX_KERNEL_INLINE unsigned mixed_float_log(__m128i input, __m128i valid, float* out) noexcept {
    const auto zero = _mm_setzero_si128();
    const auto tiny = _mm_and_si128(_mm_cmpgt_epi32(input, zero),
                                    _mm_cmpgt_epi32(_mm_set1_epi32(0x00800000), input));
    const auto normalized = _mm_cvtepi32_ps(_mm_and_si128(input, tiny));
    const auto bits = _mm_blendv_epi8(input, _mm_castps_si128(normalized), tiny);
    const auto bias = _mm_blendv_epi8(_mm_set1_epi32(127), _mm_set1_epi32(127 + 149), tiny);
    const auto index = _mm_and_si128(_mm_srli_epi32(bits, 12), _mm_set1_epi32(2046));
    const auto* table = grid::log_words.data();
    const auto a = _mm_load_pd(table + _mm_cvtsi128_si32(index));
    const auto b = _mm_load_pd(table + _mm_extract_epi32(index, 1));
    const auto c = N > 2 ? _mm_load_pd(table + _mm_extract_epi32(index, 2)) : a;
    const auto d = N > 3 ? _mm_load_pd(table + _mm_extract_epi32(index, 3)) : c;
    const auto even = _mm256_set_m128d(c, a);
    const auto odd = _mm256_set_m128d(d, b);
    const TablePair cell{_mm256_unpacklo_pd(even, odd), _mm256_unpackhi_pd(even, odd)};
    const auto bounds = round_float_log(float_log_table<Ops>(bits, bias, cell));
    const auto finite = _mm_castsi128_ps(_mm_or_si128(valid, tiny));

    // Both zeros give -infinity. Quiet NaNs in place and preserve their payloads.
    const auto abs = _mm_and_si128(input, _mm_set1_epi32(0x7fffffff));
    const auto inf = _mm_set1_epi32(0x7f800000);
    const auto nan = _mm_cmpgt_epi32(abs, inf);
    auto special = _mm_blendv_epi8(inf, _mm_set1_epi32(0x7fc00000), _mm_srai_epi32(input, 31));
    special = _mm_blendv_epi8(special, _mm_set1_epi32(-0x00800000), _mm_cmpeq_epi32(abs, zero));
    special = _mm_blendv_epi8(special, _mm_or_si128(input, _mm_set1_epi32(0x00400000)), nan);
    const auto result = _mm_blendv_ps(_mm_castsi128_ps(special), bounds.value, finite);
    const auto ok = _mm_or_ps(bounds.equal, _mm_andnot_ps(finite, _mm_castsi128_ps(_mm_set1_epi32(-1))));
    return store_float_log<N>(result, ok, out);
}

// The low-level prefix exposes retries to its caller. The public float array
// path can supply special results directly and handle direct runs separately.
template<class Ops, int N = 4, bool Specials = false, bool Direct = true>
RADIX_KERNEL_INLINE unsigned float_log(const float* x, float* out) noexcept {
    static_assert(N == 3 || N == 4);
    __m128 input;
    if constexpr (N == 4) input = _mm_loadu_ps(x);
    else {
        const auto pair = _mm_castsi128_ps(_mm_loadu_si64(x));
        input = _mm_movelh_ps(pair, _mm_set1_ps(x[2]));
    }
    const auto bits = _mm_castps_si128(input);
    if constexpr (Direct) {
        if (near_one(bits)) return direct_float_log<Ops, N>(input, out);
    }
    const auto valid = positive_normals(bits);
    if constexpr (Specials) {
        if (_mm_movemask_ps(_mm_castsi128_ps(valid)) != 15)
            return mixed_float_log<Ops, N>(bits, valid, out);
    }
    const auto offset = [](float v) { return (std::bit_cast<unsigned>(v) >> 12) & 2046u; };
    const auto* words = grid::log_words.data();
    TablePair cell;
    if constexpr (N == 4) {
        cell = load_pairs(words, offset(x[0]), offset(x[1]), offset(x[2]), offset(x[3]));
    } else {
        // Reuse loaded cells for repeated lanes. Some compilers otherwise
        // issue four independent lookups even for three inputs.
        const auto a = _mm_load_pd(words + offset(x[0]));
        const auto b = _mm_load_pd(words + offset(x[1]));
        const auto c = _mm_load_pd(words + offset(x[2]));
        const auto even = _mm256_set_m128d(c, a);
        const auto odd = _mm256_set_m128d(c, b);
        cell = {_mm256_unpacklo_pd(even, odd), _mm256_unpackhi_pd(even, odd)};
    }
    const auto bounds = round_float_log(float_log_table<Ops>(bits, _mm_set1_epi32(127), cell));
    auto ok = bounds.equal;
    // The generic prefix API must still call its supplied fallback for invalid inputs.
    if constexpr (!Specials) ok = _mm_and_ps(_mm_castsi128_ps(valid), ok);
    return store_float_log<N>(bounds.value, ok, out);
}

}  // namespace radix::backend::avx2
