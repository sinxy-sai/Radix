#pragma once

#include <radix/core/types.hpp>
#include <immintrin.h>

namespace radix::backend::avx512 {

template <Real T> struct RealLanes;

template <> struct RealLanes<float> {
    using V = __m512;
    static __m512i bits(V x) noexcept { return _mm512_castps_si512(x); }
    static V value(__m512i x) noexcept { return _mm512_castsi512_ps(x); }
    static V flip(V a, V b) noexcept { return value(_mm512_xor_si512(bits(a), bits(b))); }
    static V both(V a, V b) noexcept { return value(_mm512_and_si512(bits(a), bits(b))); }
    static V either(V a, V b) noexcept { return value(_mm512_or_si512(bits(a), bits(b))); }
    static V abs(V x) noexcept { return value(_mm512_andnot_si512(bits(splat(-0.)), bits(x))); }
    static V copy_sign(V x, V y) noexcept {
        return value(_mm512_ternarylogic_epi32(bits(splat(-0.)), bits(y), bits(x), 0xca));
    }
    static V tiny() noexcept { return value(_mm512_set1_epi32(1)); }
    static V adjacent(V x, __mmask16 negative, __mmask16 decreasing) noexcept {
        const auto step =
            _mm512_mask_blend_epi32(negative ^ decreasing, _mm512_set1_epi32(1), _mm512_set1_epi32(-1));
        return value(_mm512_add_epi32(bits(x), step));
    }
    template <int Mode> static V round(V x) noexcept {
        return _mm512_roundscale_ps(x, Mode | _MM_FROUND_NO_EXC);
    }
    static V add(V a, V b) noexcept { return _mm512_add_ps(a, b); }
    static V sub(V a, V b) noexcept { return _mm512_sub_ps(a, b); }
    static V div(V a, V b) noexcept { return _mm512_div_ps(a, b); }
    static V fused(V a, V b, V c) noexcept { return _mm512_fmadd_ps(a, b, c); }
    static V splat(float x) noexcept { return _mm512_set1_ps(x); }
    static V load(const float* x) noexcept { return _mm512_loadu_ps(x); }
    static void store(float* x, V v) noexcept { _mm512_storeu_ps(x, v); }
    static V choose(__mmask16 mask, V yes, V no) noexcept { return _mm512_mask_blend_ps(mask, no, yes); }
    template <int Mode> static __mmask16 cmp(V a, V b) noexcept { return _mm512_cmp_ps_mask(a, b, Mode); }
    static V mul(V a, V b) noexcept { return _mm512_mul_ps(a, b); }
    static V min(V a, V b) noexcept { return _mm512_min_ps(a, b); }
    static V max(V a, V b) noexcept { return _mm512_max_ps(a, b); }
};

template <> struct RealLanes<double> {
    using V = __m512d;
    static __m512i bits(V x) noexcept { return _mm512_castpd_si512(x); }
    static V value(__m512i x) noexcept { return _mm512_castsi512_pd(x); }
    static V flip(V a, V b) noexcept { return value(_mm512_xor_si512(bits(a), bits(b))); }
    static V both(V a, V b) noexcept { return value(_mm512_and_si512(bits(a), bits(b))); }
    static V either(V a, V b) noexcept { return value(_mm512_or_si512(bits(a), bits(b))); }
    static V abs(V x) noexcept { return value(_mm512_andnot_si512(bits(splat(-0.)), bits(x))); }
    static V copy_sign(V x, V y) noexcept {
        return value(_mm512_ternarylogic_epi32(bits(splat(-0.)), bits(y), bits(x), 0xca));
    }
    static V tiny() noexcept { return value(_mm512_set1_epi64(1)); }
    static V adjacent(V x, __mmask8 negative, __mmask8 decreasing) noexcept {
        const auto step =
            _mm512_mask_blend_epi64(negative ^ decreasing, _mm512_set1_epi64(1), _mm512_set1_epi64(-1));
        return value(_mm512_add_epi64(bits(x), step));
    }
    template <int Mode> static V round(V x) noexcept {
        return _mm512_roundscale_pd(x, Mode | _MM_FROUND_NO_EXC);
    }
    static V add(V a, V b) noexcept { return _mm512_add_pd(a, b); }
    static V sub(V a, V b) noexcept { return _mm512_sub_pd(a, b); }
    static V div(V a, V b) noexcept { return _mm512_div_pd(a, b); }
    static V fused(V a, V b, V c) noexcept { return _mm512_fmadd_pd(a, b, c); }
    static V splat(double x) noexcept { return _mm512_set1_pd(x); }
    static V load(const double* x) noexcept { return _mm512_loadu_pd(x); }
    static void store(double* x, V v) noexcept { _mm512_storeu_pd(x, v); }
    static V choose(__mmask8 mask, V yes, V no) noexcept { return _mm512_mask_blend_pd(mask, no, yes); }
    template <int Mode> static __mmask8 cmp(V a, V b) noexcept { return _mm512_cmp_pd_mask(a, b, Mode); }
    static V mul(V a, V b) noexcept { return _mm512_mul_pd(a, b); }
    static V min(V a, V b) noexcept { return _mm512_min_pd(a, b); }
    static V max(V a, V b) noexcept { return _mm512_max_pd(a, b); }
};

} // namespace radix::backend::avx512
