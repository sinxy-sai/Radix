#include "core/backend/simd/complex4.hpp"
#include "elementary/complex/root.hpp"
#include "fma_ops.hpp"
#include "single/avx2.hpp"

namespace radix::elementary::detail::complex_root {
namespace {
using backend::avx2::Complex4;
using backend::avx2::D4;
using backend::avx2::select;
using Fma = backend::math::Fused;

struct RootOps : Fma {
    static D4 root(D4 x) noexcept { return _mm256_sqrt_pd(x.v); }
};
template <Real R> inline D4 rounded(numeric::Split<D4> v, unsigned& mask) noexcept {
    const auto [lo, hi] = endpoints<R, Fma>(v);
    if constexpr (std::same_as<R, float>) {
        mask |= backend::avx2::Float4<Fma>::uncertain(lo, hi);
    } else {
        mask |= _mm256_movemask_pd(_mm256_cmp_pd(lo.v, hi.v, _CMP_NEQ_UQ));
    }
    return lo;
}
} // namespace

template <ComplexScalar T> T fused(T z) noexcept {
    return scalar<Fma>(z);
}

template <ComplexScalar T> void batch(const T* x, T* out, std::size_t count) noexcept {
    using R = typename T::value_type;
    std::size_t j = 0;
    for (; j + 4 <= count; j += 4) {
        const auto z = Complex4::load(x + j);
        const D4 a = magnitude(z.real), b = magnitude(z.imag);
        const auto good_x = _mm256_cmp_pd(a.v, _mm256_set1_pd(0x1p480), _CMP_LE_OQ);
        const auto good_y = _mm256_and_pd(_mm256_cmp_pd(b.v, _mm256_set1_pd(0x1p-480), _CMP_GE_OQ),
                                          _mm256_cmp_pd(b.v, _mm256_set1_pd(0x1p480), _CMP_LE_OQ));
        const auto valid = _mm256_and_pd(good_x, good_y);
        unsigned mask = 15 ^ _mm256_movemask_pd(valid);
        if (mask == 15) {
            if (backend::avx2::all(
                    _mm256_and_pd(good_x, _mm256_cmp_pd(b.v, _mm256_setzero_pd(), _CMP_EQ_OQ)))) {
                const auto negative = _mm256_cmp_pd(z.real.v, _mm256_setzero_pd(), _CMP_LT_OQ);
                const auto value = RootOps::root(a);
                const auto sign = _mm256_and_pd(_mm256_set1_pd(-0.), z.imag.v);
                const D4 im = _mm256_and_pd(negative, value.v);
                Complex4{_mm256_andnot_pd(negative, value.v), _mm256_xor_pd(im.v, sign)}.store(out + j);
                continue;
            }
            for (unsigned i = 0; i < 4; ++i) out[j + i] = fused(x[j + i]);
            continue;
        }
        const D4 y = select(valid, b, 1.);
        const auto v = parts<R, RootOps>(select(valid, a, 1.), y, y);
        const auto t = rounded<R>(v.large, mask);
        const auto u = rounded<R>(v.small, mask);
        const auto negative = _mm256_cmp_pd(z.real.v, _mm256_setzero_pd(), _CMP_LT_OQ);
        const auto real = select(negative, u, t);
        const auto imag = select(negative, t, u);
        const auto sign = _mm256_and_pd(_mm256_set1_pd(-0.), z.imag.v);
        T saved[4];
        if (mask) z.store(saved);
        Complex4{real, _mm256_xor_pd(imag.v, sign)}.store(out + j);
        while (mask) {
            const auto i = Complex4::first<T>(mask);
            out[j + i] = fused(saved[i]);
            mask &= mask - 1;
        }
    }
    for (; j < count; ++j) out[j] = fused(x[j]);
}

template Complex<float> fused(Complex<float>) noexcept;
template Complex<double> fused(Complex<double>) noexcept;
template void batch(const Complex<float>*, Complex<float>*, std::size_t) noexcept;
template void batch(const Complex<double>*, Complex<double>*, std::size_t) noexcept;
} // namespace radix::elementary::detail::complex_root
