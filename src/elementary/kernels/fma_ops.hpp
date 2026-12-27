#pragma once

// Included only from translation units compiled for AVX2 + FMA3.
#include "core/backend/compensated.hpp"
#include "series_cell.hpp"
#include <immintrin.h>
#include <bit>
#include <cmath>

namespace radix::backend::math {

struct Fused {
    static constexpr bool fused = true;

    // The selected cell guarantees that value.hi - head is exact. The
    // first cell of an odd function has value = 0 and slope = 1.
    static RADIX_KERNEL_INLINE Split<double> linear(Split<double> value, Split<double> slope,
                                                    double t) noexcept {
        const auto shift = std::bit_cast<__m128d>(value);
        const auto scale = std::bit_cast<__m128d>(slope);
        const auto delta = _mm_set1_pd(t);
        const auto pair = _mm_fmadd_pd(scale, delta, shift);
        const auto error = _mm_fmadd_sd(scale, delta, _mm_sub_sd(shift, pair));
        const auto correction = _mm_add_sd(_mm_unpackhi_pd(pair, pair), error);
        return {_mm_cvtsd_f64(pair), _mm_cvtsd_f64(correction)};
    }

    // Evaluate the two independent linear terms in one packed FMA,
    // keeping exactly the same rounding points as scalar Estrin.
    static inline double cubic(double x, double z, const double* c) noexcept {
        const auto terms = _mm_fmadd_pd(_mm_set1_pd(x), _mm_set_pd(c[3], c[1]), _mm_set_pd(c[2], c[0]));
        return std::fma(z, _mm_cvtsd_f64(_mm_unpackhi_pd(terms, terms)), _mm_cvtsd_f64(terms));
    }

    static inline double polynomial8(double t, double z, const tables::SeriesTail& c) noexcept {
        const auto tt = _mm_set1_pd(t);
        const auto first = _mm_fmadd_pd(tt, _mm_load_pd(c.odd), _mm_load_pd(c.even));
        const auto second = _mm_fmadd_pd(tt, _mm_load_pd(c.odd + 2), _mm_load_pd(c.even + 2));
        const auto halves = _mm_fmadd_pd(_mm_set1_pd(z), second, first);
        return madd(z * z, _mm_cvtsd_f64(_mm_unpackhi_pd(halves, halves)),
                    _mm_cvtsd_f64(halves));
    }

    static inline Split<double> log_parts(int k, const double* step, const double* cell) noexcept {
        const auto d = _mm_cvtepi32_pd(_mm_set1_epi32(k));
        const auto v = _mm_fmadd_pd(d, _mm_load_pd(step), _mm_load_pd(cell));
        return {_mm_cvtsd_f64(v), _mm_cvtsd_f64(_mm_unpackhi_pd(v, v))};
    }

    static inline double significand(double x) noexcept {
        const auto mask = _mm_castsi128_pd(_mm_set1_epi64x(0xfffffffffffffLL));
        return _mm_cvtsd_f64(_mm_or_pd(_mm_and_pd(_mm_set1_pd(x), mask), _mm_set1_pd(1.)));
    }

    // The magnitude has already been proved positive by the endpoint test.
    static inline double signed_magnitude(double magnitude, double input) noexcept {
        const auto sign = _mm_and_pd(_mm_set1_pd(input), _mm_set1_pd(-0.));
        return _mm_cvtsd_f64(_mm_xor_pd(_mm_set1_pd(magnitude), sign));
    }

    static inline double clear_bits(double x, long long mask) noexcept {
        const auto bits = _mm_castsi128_pd(_mm_set1_epi64x(mask));
        return _mm_cvtsd_f64(_mm_andnot_pd(bits, _mm_set_sd(x)));
    }

    // These comparisons only see positive finite inputs. In particular,
    // neither NaN propagation nor the sign of zero depends on their order.
    static inline double minimum(double a, double b) noexcept {
        return _mm_cvtsd_f64(_mm_min_sd(_mm_set_sd(a), _mm_set_sd(b)));
    }
    static inline double maximum(double a, double b) noexcept {
        return _mm_cvtsd_f64(_mm_max_sd(_mm_set_sd(a), _mm_set_sd(b)));
    }

    // This translation unit also targets AVX2. Keep both choices in
    // vector registers instead of moving the high and low words to GPRs.
    static inline double select(unsigned bit, double yes, double no) noexcept {
        const auto mask = _mm_castsi128_pd(_mm_set1_epi32(-static_cast<int>(bit)));
        return _mm_cvtsd_f64(_mm_blendv_pd(_mm_set_sd(no), _mm_set_sd(yes), mask));
    }

    // In a translation unit targeting FMA3, scalar fma lowers directly
    // to the hardware instruction without assembling three XMM values.
    static inline double madd(double a, double b, double c) noexcept {
        return std::fma(a, b, c);
    }

    template<class V>
    static inline V madd(const V& a, const V& b, const V& c) noexcept {
        return _mm256_fmadd_pd(a.v, b.v, c.v);
    }

    // The rounded product p is computed separately. Fused subtraction
    // recovers a*b-p in one instruction without rounding a*b again.
    static inline double residual(double a, double b, double p) noexcept {
        return std::fma(a, b, -p);
    }

    template<class V>
    static inline V residual(const V& a, const V& b, const V& p) noexcept {
        return _mm256_fmsub_pd(a.v, b.v, p.v);
    }

    static inline double difference(double x, double a, double b) noexcept {
        return std::fma(-a, b, x);
    }

    template<class V>
    static inline V difference(const V& x, const V& a, const V& b) noexcept {
        return _mm256_fnmadd_pd(a.v, b.v, x.v);
    }
};

}  // namespace radix::backend::math
