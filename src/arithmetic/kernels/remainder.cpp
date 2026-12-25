#include "dispatch.hpp"
#include <radix/arithmetic.hpp>
#include <bit>
#include <cmath>
#include <immintrin.h>
#include <limits>

namespace radix::arithmetic::detail {

template<Real T>
T native_remainder(T x, T y) noexcept {
    const T a = std::abs(x), b = std::abs(y);
    // An integral quotient and a single fused subtraction give an exact
    // residual whenever it is in [0,b). This also covers a < b. Other
    // cases include exceptional inputs and quotients rounded up to a tie.
    using U = std::conditional_t<std::same_as<T, float>, std::uint32_t, std::uint64_t>;
    constexpr U inf = std::bit_cast<U>(std::numeric_limits<T>::infinity());
    constexpr U span = U{std::numeric_limits<T>::digits} << (std::numeric_limits<T>::digits - 1);
    const auto ax = std::bit_cast<U>(a), ay = std::bit_cast<U>(b);
    if (ay - 1 >= inf - 1 || ax >= inf || ax >= ay + span)
        return integer_remainder(x, y);
    const T q = std::floor(a / b);
    const T r = std::fma(-q, b, a);
    if (std::bit_cast<U>(r) < ay) return backend::avx2::signed_magnitude(r, x);
    return integer_remainder(x, y);
}
template float native_remainder(float, float) noexcept;
template double native_remainder(double, double) noexcept;

}  // namespace radix::arithmetic::detail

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
            out[j] = arithmetic::detail::integer_remainder(a[Left ? 0 : j], b[Right ? 0 : j]);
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
