#pragma once

#include "batch.hpp"
#include "core/backend/simd/double4.hpp"
#include <limits>
#include <utility>

namespace radix::backend::avx2 {

template <class Ops> struct Float4 : Ops {
    using Vector = D4;
    using Mask = __m256d;
    static constexpr unsigned width = 4;

    template <bool Broadcast> static D4 load(VectorView<float> data, std::size_t i) noexcept {
        return load_group<Broadcast>(data, i);
    }
    static D4 abs(D4 x) noexcept { return magnitude(x); }
    static D4 sqrt(D4 x) noexcept { return _mm256_sqrt_pd(x.v); }
    static D4 maximum(D4 a, D4 b) noexcept { return _mm256_max_pd(a.v, b.v); }
    static D4 minimum(D4 a, D4 b) noexcept { return _mm256_min_pd(a.v, b.v); }
    static Mask less(D4 a, D4 b) noexcept { return _mm256_cmp_pd(a.v, b.v, _CMP_LT_OQ); }
    static D4 parity(D4 v, D4 code) noexcept {
        const auto sign = _mm256_slli_epi64(_mm256_castpd_si256(code.v), 63);
        return _mm256_xor_pd(v.v, _mm256_castsi256_pd(sign));
    }
    static D4 choose(Mask m, D4 a, D4 b) noexcept { return select(m, a, b); }
    static bool all(Mask valid) noexcept { return avx2::all(valid); }
    static Mask both(Mask m, Mask n) noexcept { return _mm256_and_pd(m, n); }
    static Mask equal_zero(D4 x) noexcept { return _mm256_cmp_pd(x.v, _mm256_setzero_pd(), _CMP_EQ_OQ); }
    static Mask positive(D4 x) noexcept {
        return both(_mm256_cmp_pd(x.v, _mm256_setzero_pd(), _CMP_GT_OQ),
                    _mm256_cmp_pd(x.v, _mm256_set1_pd(std::numeric_limits<double>::infinity()), _CMP_LT_OQ));
    }
    static Mask bounded(D4 x, double limit) noexcept {
        return _mm256_cmp_pd(magnitude(x), _mm256_set1_pd(limit), _CMP_LE_OQ);
    }
    static D4 with_sign(D4 v, D4 x) noexcept {
        return _mm256_or_pd(magnitude(v), _mm256_and_pd(x.v, _mm256_set1_pd(-0.)));
    }

    // Exponent bits increase by one at the midpoint of each binade.
    // Widened float inputs, including subnormals, are normal doubles.
    static std::pair<D4, D4> normalize(D4 x) noexcept {
        const auto bits = _mm256_castpd_si256(x.v);
        const auto k = _mm256_srli_epi64(_mm256_add_epi64(bits, _mm256_set1_epi64x(1LL << 51)), 52);
        const auto shift = _mm256_slli_epi64(_mm256_sub_epi64(k, _mm256_set1_epi64x(1023)), 52);
        const auto m = _mm256_castsi256_pd(_mm256_sub_epi64(bits, shift));
        const auto biased = _mm256_or_si256(k, _mm256_set1_epi64x(0x4330000000000000LL));
        const D4 e = D4{_mm256_castsi256_pd(biased)} - (0x1p52 + 1023.);
        return {m, e};
    }

    // The rounded index carries the low 3 residue bits and a signed
    // integral exponent in the next 11 bits.
    static D4 factor(D4 code, D4) noexcept {
        const auto bits = _mm256_castpd_si256(code.v);
        const auto indices = _mm256_and_si256(bits, _mm256_set1_epi64x(7));
        const auto head = _mm256_i64gather_pd(math::eighths.data(), indices, 8);
        const auto shift = _mm256_slli_epi64(_mm256_srli_epi64(bits, 3), 52);
        return _mm256_castsi256_pd(_mm256_add_epi64(_mm256_castpd_si256(head), shift));
    }

    template <Op K> static D4 logarithm(D4 x, D4 arg) noexcept {
        return math::float_logarithm<K, Float4>(x, arg);
    }

    static unsigned store(D4 v, double guard, Mask valid, float* out) noexcept {
        return interval(v * (1. - guard), v * (1. + guard), valid, out);
    }

    static unsigned uncertain(D4 lower, D4 upper) noexcept {
        const auto lo = _mm256_cvtpd_ps(lower.v), hi = _mm256_cvtpd_ps(upper.v);
        const auto same = _mm_cmpeq_epi32(_mm_castps_si128(lo), _mm_castps_si128(hi));
        return 15 ^ _mm_movemask_ps(_mm_castsi128_ps(same));
    }

    static unsigned uncertain(D4 lower, D4 upper, Mask valid) noexcept {
        return uncertain(lower, upper) | (15 ^ _mm256_movemask_pd(valid));
    }

    static unsigned interval(D4 lower, D4 upper, Mask valid, float* out) noexcept {
        _mm_storeu_ps(out, _mm256_cvtpd_ps(lower.v));
        return uncertain(lower, upper, valid);
    }
};

} // namespace radix::backend::avx2
