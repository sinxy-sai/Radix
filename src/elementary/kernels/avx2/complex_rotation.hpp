#pragma once

#include "../fma_ops.hpp"
#include "../complex_rotation.hpp"
#include "hyperbolic.hpp"

#include <cstring>

namespace radix::elementary::detail::rotation {
using backend::avx2::D4;
using Fma = math::Fused;

static inline Split<D4> flip(Split<D4> value, __m256d sign) noexcept {
    return {_mm256_xor_pd(value.hi.v, sign), _mm256_xor_pd(value.lo.v, sign)};
}

RADIX_KERNEL_INLINE Parts<D4> phases(Split<D4> p) noexcept {
    const D4 code = p.hi * (math::two_over_pi * 256.) + math::rounding_bias;
    const auto bits = _mm256_castpd_si256(code.v);
    const auto index = _mm256_and_si256(bits, _mm256_set1_epi64x(511));
    const auto load = [](unsigned i) {
        __m256d cell;
        static_assert(sizeof(backend::tables::Rotation) == sizeof(cell));
        std::memcpy(&cell, &backend::tables::rotations[i], sizeof(cell));
        return cell;
    };
    const auto a = load(_mm256_extract_epi32(index, 0)), b = load(_mm256_extract_epi32(index, 2));
    const auto c = load(_mm256_extract_epi32(index, 4)), d = load(_mm256_extract_epi32(index, 6));
    const auto h0 = _mm256_unpacklo_pd(a, b), h1 = _mm256_unpacklo_pd(c, d);
    const auto l0 = _mm256_unpackhi_pd(a, b), l1 = _mm256_unpackhi_pd(c, d);
    const Split<D4> s{_mm256_permute2f128_pd(h0, h1, 0x20), _mm256_permute2f128_pd(l0, l1, 0x20)};
    const Split<D4> co{_mm256_permute2f128_pd(h0, h1, 0x31), _mm256_permute2f128_pd(l0, l1, 0x31)};
    const auto sign = _mm256_and_pd(_mm256_castsi256_pd(_mm256_slli_epi64(bits, 54)), _mm256_set1_pd(-0.));
    return circular<Fma>(p, code - math::rounding_bias, flip(s, sign), flip(co, sign));
}

template <ComplexOp K> RADIX_KERNEL_INLINE Scale<D4> factors(D4 x) noexcept {
    if constexpr (exponential_rotation<K>) {
        const backend::avx2::ExpStep step(x * exp_steps<K>);
        const auto h = backend::avx2::gather(backend::tables::exp_hi, step.i);
        const auto l = backend::avx2::gather(backend::tables::exp_lo, step.i);
        return amplitude<K, Fma>(x, step.n, h, l, step.scale(1.));
    } else {
        const D4 a = magnitude(x);
        const bool local = backend::avx2::all(_mm256_cmp_pd(a.v, D4{8.}.v, _CMP_LE_OQ));
        const auto s = local ? backend::avx2::shifted<Op::sinh, Fma>(a)
                             : backend::avx2::hyperbolic_value<Op::sinh, Fma>(a);
        const auto c = local ? backend::avx2::shifted<Op::cosh, Fma>(a)
                             : backend::avx2::hyperbolic_value<Op::cosh, Fma>(a);
        return {flip(s, _mm256_and_pd(x.v, _mm256_set1_pd(-0.))), c};
    }
}
} // namespace radix::elementary::detail::rotation
