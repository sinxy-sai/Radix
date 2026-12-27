#pragma once

#include "../dispatch.hpp"
#include <radix/elementary/roots.hpp>
#include "core/backend/simd/double4.hpp"
#include "../cube.hpp"
#include "core/backend/compensated.hpp"

namespace radix::backend::avx2 {

template <class Ops, Real T> RADIX_KERNEL_INLINE unsigned cube_root(D4 x, D4& result) noexcept {
    const auto raw = _mm256_castpd_si256(magnitude(x));
    const auto e = _mm256_srli_epi64(raw, 52);
    // floor(e / 3) = (43691 * e) >> 17 throughout the exponent range.
    const auto q = _mm256_srli_epi64(_mm256_mul_epu32(e, _mm256_set1_epi64x(43691)), 17);
    const auto j = _mm256_sub_epi64(_mm256_sub_epi64(e, q), _mm256_slli_epi64(q, 1));
    const auto fraction = _mm256_and_si256(raw, _mm256_set1_epi64x(0xfffffffffffffLL));
    const auto i = _mm256_srli_epi64(fraction, 48);
    const auto index = _mm256_add_epi64(i, _mm256_slli_epi64(j, 4));
    const auto a = _mm256_or_si256(fraction, _mm256_set1_epi64x(0x3ff0000000000000LL));
    const auto center = _mm256_or_si256(_mm256_slli_epi64(i, 48), _mm256_set1_epi64x(0x3ff0800000000000LL));
    const D4 inverse = _mm256_i64gather_pd(tables::cube_inverse, i, 8);
    const D4 base = _mm256_i64gather_pd(tables::cube_base, index, 8);
    const D4 t = (D4{_mm256_castsi256_pd(a)} - D4{_mm256_castsi256_pd(center)}) * inverse;
    const D4 r = math::cube_seed<Ops>(t, base);
    D4 root;
    unsigned retry;
    if constexpr (std::same_as<T, float>) {
        const auto lo = _mm256_cvtpd_ps((r - math::cube_seed_guard).v);
        const auto hi = _mm256_cvtpd_ps((r + math::cube_seed_guard).v);
        retry = _mm_movemask_ps(_mm_cmpneq_ps(lo, hi));
        root = r;
    } else {
        const D4 m = _mm256_castsi256_pd(_mm256_add_epi64(a, _mm256_slli_epi64(j, 52)));
        const auto delta = math::cube_correction<Ops>(m, r);
        root = r + (delta - math::cube_step_guard);
        const D4 upper = r + (delta + math::cube_step_guard);
        retry = _mm256_movemask_pd(_mm256_cmp_pd(root.v, upper.v, _CMP_NEQ_UQ));
    }
    const D4 scale = _mm256_castsi256_pd(_mm256_slli_epi64(_mm256_add_epi64(q, _mm256_set1_epi64x(682)), 52));
    result = _mm256_or_pd((root * scale).v, _mm256_and_pd(x.v, _mm256_set1_pd(-0.)));
    const auto invalid = _mm256_or_si256(_mm256_cmpeq_epi64(e, _mm256_setzero_si256()),
                                         _mm256_cmpeq_epi64(e, _mm256_set1_epi64x(2047)));
    return retry | _mm256_movemask_pd(_mm256_castsi256_pd(invalid));
}

template <class Ops, Real T> RADIX_KERNEL_INLINE unsigned hypotenuse(D4 x, D4 y, D4& result) noexcept {
    const D4 p = x * x, q = y * y;
    const D4 hi = p + q;
    const D4 r = _mm256_sqrt_pd(hi.v);
    if constexpr (std::same_as<T, float>) {
        // The scalar kernel resolves only midpoint hits and NaNs.
        result = r;
        const auto mask = _mm256_set1_epi64x(elementary::detail::float_tail);
        const auto half = _mm256_set1_epi64x(elementary::detail::float_midpoint);
        const auto tail = _mm256_and_si256(_mm256_castpd_si256(r.v), mask);
        const auto tie = _mm256_castsi256_pd(_mm256_cmpeq_epi64(tail, half));
        const auto nan = _mm256_cmp_pd(r.v, r.v, _CMP_UNORD_Q);
        return _mm256_movemask_pd(_mm256_or_pd(tie, nan));
    } else {
        // Compare against the squared midpoint as in numeric::rounded_root.
        // The low word includes the rounding of both products and the sum.
        const D4 lo = math::sum(p, q).lo + (Ops::residual(x, x, p) + Ops::residual(y, y, q));
        const D4 d = Ops::difference(hi, r, r) + lo;
        const auto sign = _mm256_cmpgt_epi64(_mm256_setzero_si256(), _mm256_castpd_si256(d.v));
        const auto step = _mm256_or_si256(sign, _mm256_set1_epi64x(1));
        const D4 other = _mm256_castsi256_pd(_mm256_add_epi64(_mm256_castpd_si256(r.v), step));
        const D4 half = r * magnitude(other - r), distance = magnitude(d);
        result = select(_mm256_cmp_pd(distance.v, half.v, _CMP_LT_OQ), r, other);
        const D4 margin = hi * 0x1p-98;
        const auto safe = _mm256_and_pd(_mm256_cmp_pd(hi.v, D4{0x1p-800}.v, _CMP_GE_OQ),
                                        _mm256_cmp_pd(hi.v, D4{0x1p880}.v, _CMP_LE_OQ));
        const auto inside = _mm256_and_pd(_mm256_cmp_pd(magnitude(distance - half), margin.v, _CMP_GT_OQ),
                                          _mm256_cmp_pd((distance + margin).v, (2. * half).v, _CMP_LT_OQ));
        return 15 ^ _mm256_movemask_pd(_mm256_and_pd(safe, inside));
    }
}

} // namespace radix::backend::avx2
