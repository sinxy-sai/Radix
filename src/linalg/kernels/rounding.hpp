#pragma once

#include "core/backend/simd/fp64.hpp"
#include <algorithm>
#include <bit>
#include <cstdint>

namespace radix::linalg::detail::simd {
namespace {
using namespace backend::simd;

// Accumulate bits that changed in any shifted high. Test the sign,
// exponent and (when folding across lanes) leading fraction bits once
// at the end. Cancellation cannot hide an excursion outside the interval.
RADIX_KERNEL_INLINE V record_changes(V changes, V high, V offset) noexcept {
#ifdef RADIX_SIMD_512
    return _mm512_castsi512_pd(_mm512_ternarylogic_epi64(
        _mm512_castpd_si512(changes), _mm512_castpd_si512(high), _mm512_castpd_si512(offset), 0xf6));
#else
    return _mm256_or_pd(changes, _mm256_xor_pd(high, offset));
#endif
}

template <int Fraction>
constexpr std::int64_t leading_mask = -(std::int64_t{1} << (52 - Fraction));

template <int Fraction>
RADIX_KERNEL_INLINE bool escaped(V changes) noexcept {
#ifdef RADIX_SIMD_512
    return _mm512_test_epi64_mask(_mm512_castpd_si512(changes), _mm512_set1_epi64(leading_mask<Fraction>)) != 0;
#else
    return !_mm256_testz_si256(_mm256_castpd_si256(changes), _mm256_set1_epi64x(leading_mask<Fraction>));
#endif
}

// An estimate is sufficient: we validate every high before use. Scaling
// with the matrix keeps the uncertainty narrow for very small entries.
RADIX_KERNEL_INLINE double estimated_product(const double* row, double x_peak) noexcept {
    const double sample = peak_lane(absolute(unaligned(row)));
    if (!(sample > 0.)) return 4. * x_peak;
    return std::clamp(4. * sample * x_peak, 0x1p-880, 0x1p960);
}

// Each binary32 product is exact in double. Bound the absolute sum
// by sqrt(sum(x^2) * sum(a^2)). For k <= 16384 the relative errors
// of both square sums are < 2^-38. Four units of roundoff per step
// also cover the square root and the two interval endpoints. For
// nonzero finite binary32 inputs all these products are normal.
RADIX_KERNEL_INLINE double squared_radius(double xx, double length) noexcept {
    const double scale = length * 0x1p-51;
    return xx * (scale * scale);
}

RADIX_KERNEL_INLINE V product_radius(V aa, double scale) noexcept {
#ifdef RADIX_SIMD_512
    return _mm512_sqrt_pd(times(aa, splat(scale)));
#else
    return _mm256_sqrt_pd(times(aa, splat(scale)));
#endif
}

// Return a retry mask. Compare encodings so that opposite zeros never
// certify the sign. The supplied radius includes endpoint roundoff.
RADIX_KERNEL_INLINE unsigned narrow_interval(V h, V radius, float* out) noexcept {
#ifdef RADIX_SIMD_512
    const auto l = _mm512_cvtpd_ps(minus(h, radius)), u = _mm512_cvtpd_ps(plus(h, radius));
    _mm256_storeu_ps(out, l);
    const auto equal = _mm256_cmpeq_epi32(_mm256_castps_si256(l), _mm256_castps_si256(u));
    return 255u ^ unsigned(_mm256_movemask_ps(_mm256_castsi256_ps(equal)));
#else
    const auto l = _mm256_cvtpd_ps(minus(h, radius)), u = _mm256_cvtpd_ps(plus(h, radius));
    _mm_storeu_ps(out, l);
    const auto equal = _mm_cmpeq_epi32(_mm_castps_si128(l), _mm_castps_si128(u));
    return 15u ^ unsigned(_mm_movemask_ps(_mm_castsi128_ps(equal)));
#endif
}

// The high word is exact. Round the two low endpoints outwards where
// available, then add the high word in round-to-nearest. On AVX2 the
// caller budgets an extra rounding of each endpoint in the radius.
RADIX_KERNEL_INLINE unsigned merge_interval(V h, V l, V radius, double* out) noexcept {
#ifdef RADIX_SIMD_512
    const V a = _mm512_sub_round_pd(l, radius, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
    const V b = _mm512_add_round_pd(l, radius, _MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC);
    const V lower = plus(h, a), upper = plus(h, b);
    write_unaligned(out, lower);
    return _mm512_cmpneq_epi64_mask(_mm512_castpd_si512(lower), _mm512_castpd_si512(upper));
#else
    const V lower = plus(h, minus(l, radius)), upper = plus(h, plus(l, radius));
    write_unaligned(out, lower);
    const auto equal = _mm256_cmpeq_epi64(_mm256_castpd_si256(lower), _mm256_castpd_si256(upper));
    return 15u ^ unsigned(_mm256_movemask_pd(_mm256_castsi256_pd(equal)));
#endif
}

RADIX_KERNEL_INLINE unsigned outside(V v, V upper) noexcept {
#ifdef RADIX_SIMD_512
    return _mm512_cmp_pd_mask(v, upper, _CMP_NLE_UQ);
#else
    return unsigned(_mm256_movemask_pd(_mm256_cmp_pd(v, upper, _CMP_NLE_UQ)));
#endif
}
} // namespace
} // namespace radix::linalg::detail::simd
