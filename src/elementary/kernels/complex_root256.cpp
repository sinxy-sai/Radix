#include "core/backend/simd/complex4.hpp"
#include "complex_root.hpp"
#include "fma_ops.hpp"

namespace radix::elementary::detail {
namespace {
using backend::avx2::Complex4;
using backend::avx2::D4;

struct RootOps : backend::math::Fused {
    static D4 root(D4 x) noexcept { return _mm256_sqrt_pd(x.v); }
};
} // namespace

template <ComplexScalar T> std::size_t complex_sqrt256(const T* x, T* out, std::size_t count) noexcept {
    using R = typename T::value_type;
    std::size_t j = 0;
    for (; j + 4 <= count; j += 4) {
        const auto z = Complex4::load(x + j);
        const D4 a = magnitude(z.real), b = magnitude(z.imag);
        const auto good_x = _mm256_cmp_pd(a.v, _mm256_set1_pd(0x1p480), _CMP_LE_OQ);
        const auto good_y = _mm256_and_pd(_mm256_cmp_pd(b.v, _mm256_set1_pd(0x1p-480), _CMP_GE_OQ),
                                          _mm256_cmp_pd(b.v, _mm256_set1_pd(0x1p480), _CMP_LE_OQ));
        if (_mm256_movemask_pd(_mm256_and_pd(good_x, good_y)) != 15) break;
        const auto [t, u] = root_parts<R, RootOps>(a, b);
        const auto negative = _mm256_cmp_pd(z.real.v, _mm256_setzero_pd(), _CMP_LT_OQ);
        const auto real = backend::avx2::select(negative, u, t);
        const auto imag = backend::avx2::select(negative, t, u);
        const auto sign = _mm256_and_pd(_mm256_set1_pd(-0.), z.imag.v);
        Complex4{real, _mm256_xor_pd(imag.v, sign)}.store(out + j);
    }
    return j;
}

template std::size_t complex_sqrt256(const Complex<float>*, Complex<float>*, std::size_t) noexcept;
template std::size_t complex_sqrt256(const Complex<double>*, Complex<double>*, std::size_t) noexcept;
} // namespace radix::elementary::detail
