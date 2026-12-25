#include "dispatch.hpp"
#include <radix/arithmetic.hpp>
#include <bit>
#include <immintrin.h>

namespace radix::backend::avx2 {
namespace {

// For |x| >= |y| both operands are multiples of the least significant
// bit of y. Hence an FMA residual inside [0, |y|) is exact. A quotient
// rounded across an integer boundary fails the check and is repaired.
unsigned group(__m256d x, __m256d y, double* out) noexcept {
    const auto sign = _mm256_set1_pd(-0.);
    const auto a = _mm256_andnot_pd(sign, x), b = _mm256_andnot_pd(sign, y);
    const auto q = _mm256_floor_pd(_mm256_div_pd(a, b));
    const auto r = _mm256_fnmadd_pd(q, b, a);
    const auto valid = _mm256_and_pd(_mm256_cmp_pd(r, _mm256_setzero_pd(), _CMP_GE_OQ),
                                     _mm256_cmp_pd(r, b, _CMP_LT_OQ));
    _mm256_storeu_pd(out, _mm256_or_pd(_mm256_andnot_pd(sign, r), _mm256_and_pd(sign, x)));
    return _mm256_movemask_pd(valid) ^ 15;
}

unsigned group(__m256 x, __m256 y, float* out) noexcept {
    const auto sign = _mm256_set1_ps(-0.f);
    const auto a = _mm256_andnot_ps(sign, x), b = _mm256_andnot_ps(sign, y);
    const auto q = _mm256_floor_ps(_mm256_div_ps(a, b));
    const auto r = _mm256_fnmadd_ps(q, b, a);
    const auto valid = _mm256_and_ps(_mm256_cmp_ps(r, _mm256_setzero_ps(), _CMP_GE_OQ),
                                     _mm256_cmp_ps(r, b, _CMP_LT_OQ));
    _mm256_storeu_ps(out, _mm256_or_ps(_mm256_andnot_ps(sign, r), _mm256_and_ps(sign, x)));
    return _mm256_movemask_ps(valid) ^ 255;
}

template<bool Broadcast, Real T>
auto load(VectorView<T> v, std::size_t i) noexcept {
    if constexpr (std::same_as<T, double>)
        return Broadcast ? _mm256_set1_pd(v[0]) : _mm256_loadu_pd(v.data() + i);
    else
        return Broadcast ? _mm256_set1_ps(v[0]) : _mm256_loadu_ps(v.data() + i);
}

template<bool Left, bool Right, Real T>
std::size_t loop(VectorView<T> a, VectorView<T> b, std::span<T> out) noexcept {
    constexpr auto lanes = 32 / sizeof(T);
    const auto end = out.size() / lanes * lanes;
    for (std::size_t i = 0; i < end; i += lanes) {
        auto mask = group(load<Left>(a, i), load<Right>(b, i), out.data() + i);
        while (mask) {
            const auto j = i + std::countr_zero(mask);
            out[j] = arithmetic::fmod(a[Left ? 0 : j], b[Right ? 0 : j]);
            mask &= mask - 1;
        }
    }
    return end;
}

}  // namespace

template<Real T>
std::size_t remainder_prefix(VectorView<T> a, VectorView<T> b, std::span<T> out) noexcept {
    if (a.size() == 1) return loop<true, false>(a, b, out);
    if (b.size() == 1) return loop<false, true>(a, b, out);
    return loop<false, false>(a, b, out);
}

template std::size_t remainder_prefix(VectorView<float>, VectorView<float>, std::span<float>) noexcept;
template std::size_t remainder_prefix(VectorView<double>, VectorView<double>, std::span<double>) noexcept;

}  // namespace radix::backend::avx2
