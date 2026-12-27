#include "complex.hpp"

#include "core/backend/simd/complex4.hpp"
#include "core/numeric/complex_division.hpp"
#include <immintrin.h>
#include <limits>

namespace radix::arithmetic::detail {
namespace {
using backend::avx2::D4;
using backend::avx2::magnitude;

struct VectorOps {
    static D4 fma(D4 x, D4 y, D4 z) noexcept { return _mm256_fmadd_pd(x.v, y.v, z.v); }
    static D4 abs(D4 z) noexcept { return magnitude(z); }
};

using backend::avx2::Complex4;

bool divide_four(Complex4 x, Complex4 y, Complex<float>* out) noexcept {
    const auto inv = D4(1.) / (y.real * y.real + y.imag * y.imag);
    const auto r = (x.real * y.real + x.imag * y.imag) * inv;
    const auto i = (x.imag * y.real - x.real * y.imag) * inv;
    const auto ambiguous = [](D4 v) {
        const auto a = _mm256_cvtpd_ps((v * D4(1. - 0x1p-49)).v);
        const auto b = _mm256_cvtpd_ps((v * D4(1. + 0x1p-49)).v);
        return _mm_movemask_ps(_mm_cmpneq_ps(a, b)) |
               _mm256_movemask_pd(_mm256_cmp_pd(v.v, _mm256_setzero_pd(), _CMP_EQ_OQ));
    };
    if (ambiguous(r) | ambiguous(i)) return false;
    Complex4{r, i}.store(out);
    return true;
}

bool divide_four(Complex4 x, Complex4 y, Complex<double>* out) noexcept {
    const auto ax = magnitude(x.real), bx = magnitude(x.imag);
    const auto ay = magnitude(y.real), by = magnitude(y.imag);
    const auto zero = _mm256_setzero_pd();
    if (_mm256_movemask_pd(_mm256_cmp_pd(by, zero, _CMP_EQ_OQ)) == 15) {
        // Both component quotients are independent, except for signs at exact zeros.
        const auto positive = _mm256_min_pd(ax, _mm256_min_pd(bx, ay));
        const auto peak = _mm256_add_pd(ax, _mm256_add_pd(bx, ay));
        const auto valid = _mm256_and_pd(
            _mm256_cmp_pd(positive, zero, _CMP_GT_OQ),
            _mm256_cmp_pd(peak, _mm256_set1_pd(std::numeric_limits<double>::max()), _CMP_LE_OQ));
        if (_mm256_movemask_pd(valid) != 15) return false;
        Complex4{x.real / y.real, x.imag / y.real}.store(out);
        return true;
    }
    const auto nonzero = [zero](__m256d v) {
        return _mm256_blendv_pd(v, _mm256_set1_pd(1.), _mm256_cmp_pd(v, zero, _CMP_EQ_OQ));
    };
    const auto low =
        _mm256_min_pd(_mm256_min_pd(nonzero(ax), nonzero(bx)), _mm256_min_pd(nonzero(ay), nonzero(by)));
    const auto high = _mm256_max_pd(_mm256_max_pd(ax, bx), _mm256_max_pd(ay, by));
    const auto small = _mm256_cmp_pd(low, _mm256_set1_pd(0x1p-200), _CMP_NGE_UQ);
    const auto large = _mm256_cmp_pd(high, _mm256_set1_pd(0x1p200), _CMP_NLE_UQ);
    const auto d = numeric::two_products<VectorOps>(y.real, y.real, y.imag, y.imag);
    const auto inv = D4(1.) / d.hi;
    const auto a = numeric::two_products<VectorOps>(x.real, y.real, x.imag, y.imag);
    const auto b = numeric::two_products<VectorOps>(x.imag, y.real, x.real, D4(0.) - y.imag);
    const auto r = numeric::quotient_bounds<VectorOps>(a, d, inv);
    const auto i = numeric::quotient_bounds<VectorOps>(b, d, inv);
    const auto valid =
        _mm256_and_pd(_mm256_cmp_pd(r.hi.v, r.lo.v, _CMP_EQ_OQ), _mm256_cmp_pd(i.hi.v, i.lo.v, _CMP_EQ_OQ));
    const auto exact_zero = _mm256_cmp_pd(_mm256_min_pd(magnitude(r.hi), magnitude(i.hi)), zero, _CMP_EQ_OQ);
    if (_mm256_movemask_pd(_mm256_andnot_pd(_mm256_or_pd(_mm256_or_pd(small, large), exact_zero), valid)) !=
        15)
        return false;
    Complex4{r.hi, i.hi}.store(out);
    return true;
}

} // namespace

template <ComplexScalar T>
std::size_t divide256(VectorView<T> x, VectorView<T> y, std::span<T> out, std::size_t first,
                      std::size_t count) noexcept {
    auto i = first;
    for (; i + 4 <= first + count; i += 4) {
        if (!divide_four(Complex4::read(x, i), Complex4::read(y, i), out.data() + i)) {
            // Neither input is overwritten until the test succeeds.
            for (auto j = i; j < i + 4; ++j)
                out[j] = radix::detail::complex_divide(x[x.size() == 1 ? 0 : j], y[y.size() == 1 ? 0 : j]);
        }
    }
    return i;
}

#define RADIX_DIVIDE(T)                                                                                      \
    template std::size_t divide256(VectorView<T>, VectorView<T>, std::span<T>, std::size_t,                  \
                                   std::size_t) noexcept
RADIX_DIVIDE(Complex<float>);
RADIX_DIVIDE(Complex<double>);
#undef RADIX_DIVIDE

} // namespace radix::arithmetic::detail
