#pragma once

#include "table.hpp"
#include "elementary/kernels/single/hyperbolic.hpp"
#include "../hyperbolic_grid.hpp"

namespace radix::backend::avx2 {

template <Op K, class Ops> RADIX_KERNEL_INLINE math::Split<D4> shifted(D4 x) noexcept {
    const D4 code = x * 32. + math::rounding_bias;
    const D4 r = x - (code - math::rounding_bias) * (1. / 32);
    const auto n = _mm256_and_si256(_mm256_castpd_si256(code.v), _mm256_set1_epi64x(511));
    if constexpr (K == Op::tanh) {
        const auto center = load_pairs(tables::tanh_grid, _mm256_slli_epi64(n, 1));
        return math::shifted_tanh<Ops>(r, {center.head, center.tail});
    } else {
        // Transpose the four aligned cells into separate high and low words.
        const auto offsets = _mm256_slli_epi64(n, 2);
        const auto* table = tables::sinh_cosh_grid;
        const auto a = _mm256_load_pd(table + _mm256_extract_epi32(offsets, 0));
        const auto b = _mm256_load_pd(table + _mm256_extract_epi32(offsets, 2));
        const auto c = _mm256_load_pd(table + _mm256_extract_epi32(offsets, 4));
        const auto d = _mm256_load_pd(table + _mm256_extract_epi32(offsets, 6));
        const auto ab = _mm256_unpacklo_pd(a, b), cd = _mm256_unpacklo_pd(c, d);
        const auto ef = _mm256_unpackhi_pd(a, b), gh = _mm256_unpackhi_pd(c, d);
        const math::Split<D4> s{_mm256_permute2f128_pd(ab, cd, 0x20), _mm256_permute2f128_pd(ab, cd, 0x31)};
        const math::Split<D4> h{_mm256_permute2f128_pd(ef, gh, 0x20), _mm256_permute2f128_pd(ef, gh, 0x31)};
        if constexpr (K == Op::sinh)
            return math::shifted_hyperbolic<Ops>(r, s, h);
        else
            return math::shifted_hyperbolic<Ops>(r, h, s);
    }
}

template <Op K, class Ops> RADIX_KERNEL_INLINE math::Split<D4> hyperbolic_value(D4 x) noexcept {
    if constexpr (math::inverse_hyperbolic<K>) {
        const auto u = math::hyperbolic_argument<K, Ops>(x, [](D4 y) { return D4{_mm256_sqrt_pd(y.v)}; });
        const auto l = log_positive<Ops, false, false>(u.hi);
        return math::from_log<K>(l, u);
    } else {
        const D4 a = K == Op::tanh ? x + x : x;
        const ExpStep step(a * (32 * exp_constants::inv_ln2));
        const auto u = math::exp_kernel<Op::expm1, Ops>(a, step.n, gather(tables::exp_hi, step.i),
                                                        gather(tables::exp_lo, step.i), step.inverse());
        const auto s = step.scale(1.);
        return math::from_expm1<K, Ops>(math::Split<D4>{u.hi * s, u.lo * s});
    }
}

template <Op K, class Ops, Real T> RADIX_KERNEL_INLINE unsigned hyperbolic(D4 x, D4& result) noexcept {
    if constexpr (!math::inverse_hyperbolic<K> && std::same_as<T, float>) {
        if (all(_mm256_cmp_pd(magnitude(x), _mm256_set1_pd(2.), _CMP_LE_OQ))) {
            result = math::float_hyperbolic<K, Ops>(x);
            const auto lo = _mm256_cvtpd_ps((result * (1. - math::float_hyperbolic_guard)).v);
            const auto hi = _mm256_cvtpd_ps((result * (1. + math::float_hyperbolic_guard)).v);
            return _mm_movemask_ps(_mm_cmpneq_ps(lo, hi));
        }
    }
    constexpr bool acosh = K == Op::acosh;
    constexpr double ceiling = K == Op::atanh                ? 1.
                               : K == Op::tanh               ? 20.
                               : math::inverse_hyperbolic<K> ? 0x1p450
                                                             : 680.;
    const D4 a = acosh ? x : D4{magnitude(x)};
    if constexpr (!math::inverse_hyperbolic<K>) {
        if (all(_mm256_cmp_pd(a.v, _mm256_set1_pd(8.), _CMP_LE_OQ))) {
            const auto v = shifted<K, Ops>(a);
            const auto bounds = grid::enclose<Ops>(v, v.hi, math::hyperbolic_grid_guard);
            result = bounds.lower;
            if constexpr (K != Op::cosh)
                result = _mm256_xor_pd(result.v, _mm256_and_pd(x.v, _mm256_set1_pd(-0.)));
            if constexpr (std::same_as<T, float>) {
                const auto lo = _mm256_cvtpd_ps((v.hi * (1. - 0x1p-48)).v);
                const auto hi = _mm256_cvtpd_ps((v.hi * (1. + 0x1p-48)).v);
                return _mm_movemask_ps(_mm_cmpneq_ps(lo, hi));
            }
            return _mm256_movemask_pd(_mm256_cmp_pd(bounds.lower.v, bounds.upper.v, _CMP_NEQ_UQ));
        }
    }
    const auto valid = _mm256_and_pd(_mm256_cmp_pd(a.v, _mm256_set1_pd(acosh ? 1. : 0x1p-28), _CMP_GT_OQ),
                                     _mm256_cmp_pd(a.v, _mm256_set1_pd(ceiling), _CMP_LT_OQ));
    const auto v = hyperbolic_value<K, Ops>(select(valid, a, acosh ? 1.5 : .5));
    unsigned retry = _mm256_movemask_pd(valid) ^ 15;
    if constexpr (std::same_as<T, float>) {
        const auto lower = _mm256_cvtpd_ps((v.hi * (1. - 0x1p-48)).v);
        const auto upper = _mm256_cvtpd_ps((v.hi * (1. + 0x1p-48)).v);
        result = v.hi;
        retry |= _mm_movemask_ps(_mm_cmpneq_ps(lower, upper));
    } else {
        const auto bounds = grid::enclose<Ops>(v, v.hi, math::hyperbolic_guard);
        result = bounds.lower;
        retry |= _mm256_movemask_pd(_mm256_cmp_pd(bounds.lower.v, bounds.upper.v, _CMP_NEQ_UQ));
    }
    if constexpr (K != Op::cosh && !acosh)
        result = _mm256_xor_pd(result.v, _mm256_and_pd(x.v, _mm256_set1_pd(-0.)));
    return retry;
}

} // namespace radix::backend::avx2
