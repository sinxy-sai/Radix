#pragma once

#include <radix/core/types.hpp>
#include <immintrin.h>

namespace radix::backend::avx2 {

// Keep the arithmetic and predicate algorithms identical at both widths.
// FMA instructions live in their own translation units.
template <Real T> struct RealLanes;

template <> struct RealLanes<float> {
    using V = __m256;
    static V copy_sign(V x, V y) noexcept {
        const auto sign = splat(-0.);
        return either(remove(sign, x), both(sign, y));
    }
    static V tiny() noexcept { return _mm256_castsi256_ps(_mm256_set1_epi32(1)); }
    static V adjacent(V x, V negative, V decreasing) noexcept {
        const auto step =
            _mm256_or_si256(_mm256_castps_si256(flip(negative, decreasing)), _mm256_set1_epi32(1));
        return _mm256_castsi256_ps(_mm256_add_epi32(_mm256_castps_si256(x), step));
    }
    static V splat(float x) noexcept { return _mm256_set1_ps(x); }
    static V load(const float* x) noexcept { return _mm256_loadu_ps(x); }
    static void store(float* x, V v) noexcept { _mm256_storeu_ps(x, v); }
    static V choose(V mask, V yes, V no) noexcept { return _mm256_blendv_ps(no, yes, mask); }
    static unsigned mask(V x) noexcept { return _mm256_movemask_ps(x); }
    template <int Mode> static V cmp(V a, V b) noexcept { return _mm256_cmp_ps(a, b, Mode); }
    template <int Mode> static V round(V x) noexcept { return _mm256_round_ps(x, Mode | _MM_FROUND_NO_EXC); }
    static V both(V a, V b) noexcept { return _mm256_and_ps(a, b); }
    static V either(V a, V b) noexcept { return _mm256_or_ps(a, b); }
    static V remove(V a, V b) noexcept { return _mm256_andnot_ps(a, b); }
    static V flip(V a, V b) noexcept { return _mm256_xor_ps(a, b); }
    static V add(V a, V b) noexcept { return _mm256_add_ps(a, b); }
    static V sub(V a, V b) noexcept { return _mm256_sub_ps(a, b); }
    static V div(V a, V b) noexcept { return _mm256_div_ps(a, b); }
    static V mul(V a, V b) noexcept { return _mm256_mul_ps(a, b); }
    static V min(V a, V b) noexcept { return _mm256_min_ps(a, b); }
    static V max(V a, V b) noexcept { return _mm256_max_ps(a, b); }
    static V abs(V x) noexcept { return remove(splat(-0.), x); }
};

template <> struct RealLanes<double> {
    using V = __m256d;
    static V copy_sign(V x, V y) noexcept {
        const auto sign = splat(-0.);
        return either(remove(sign, x), both(sign, y));
    }
    static V tiny() noexcept { return _mm256_castsi256_pd(_mm256_set1_epi64x(1)); }
    static V adjacent(V x, V negative, V decreasing) noexcept {
        const auto step =
            _mm256_or_si256(_mm256_castpd_si256(flip(negative, decreasing)), _mm256_set1_epi64x(1));
        return _mm256_castsi256_pd(_mm256_add_epi64(_mm256_castpd_si256(x), step));
    }
    static V splat(double x) noexcept { return _mm256_set1_pd(x); }
    static V load(const double* x) noexcept { return _mm256_loadu_pd(x); }
    static void store(double* x, V v) noexcept { _mm256_storeu_pd(x, v); }
    static V choose(V mask, V yes, V no) noexcept { return _mm256_blendv_pd(no, yes, mask); }
    static unsigned mask(V x) noexcept { return _mm256_movemask_pd(x); }
    template <int Mode> static V cmp(V a, V b) noexcept { return _mm256_cmp_pd(a, b, Mode); }
    template <int Mode> static V round(V x) noexcept { return _mm256_round_pd(x, Mode | _MM_FROUND_NO_EXC); }
    static V both(V a, V b) noexcept { return _mm256_and_pd(a, b); }
    static V either(V a, V b) noexcept { return _mm256_or_pd(a, b); }
    static V remove(V a, V b) noexcept { return _mm256_andnot_pd(a, b); }
    static V flip(V a, V b) noexcept { return _mm256_xor_pd(a, b); }
    static V add(V a, V b) noexcept { return _mm256_add_pd(a, b); }
    static V sub(V a, V b) noexcept { return _mm256_sub_pd(a, b); }
    static V div(V a, V b) noexcept { return _mm256_div_pd(a, b); }
    static V mul(V a, V b) noexcept { return _mm256_mul_pd(a, b); }
    static V min(V a, V b) noexcept { return _mm256_min_pd(a, b); }
    static V max(V a, V b) noexcept { return _mm256_max_pd(a, b); }
    static V abs(V x) noexcept { return remove(splat(-0.), x); }
};

} // namespace radix::backend::avx2
