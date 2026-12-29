#include "complex.hpp"
#include "core/backend/simd/double4_fma.hpp"

namespace radix::detail {
namespace {
using backend::avx2::D4;

using backend::avx2::FusedProducts;
} // namespace

Complex<double> fused_multiply(const Complex<double>& x, const Complex<double>& y) noexcept {
    const auto* a = reinterpret_cast<const double*>(&x);
    const auto u = _mm256_broadcast_pd(reinterpret_cast<const __m128d*>(&y));
    const auto w = _mm256_xor_pd(_mm256_permute_pd(u, 5), _mm256_set_pd(0., -0., 0., -0.));
    const auto p = numeric::two_products<FusedProducts>(D4(_mm256_broadcast_sd(a)), D4(u),
                                                        D4(_mm256_broadcast_sd(a + 1)), D4(w));
    const auto r = numeric::product_bounds<FusedProducts>(p);
    const auto equal = _mm256_cmp_pd(r.lo.v, r.hi.v, _CMP_EQ_OQ);
    if (backend::avx2::all(equal)) {
        Complex<double> result;
        _mm_storeu_pd(reinterpret_cast<double*>(&result), _mm256_castpd256_pd128(r.hi.v));
        return result;
    }
    return portable_multiply(x, y);
}

Complex<double> fused_divide(const Complex<double>& x, const Complex<double>& y) noexcept {
    const auto a = _mm_loadu_pd(reinterpret_cast<const double*>(&x));
    const auto b = _mm_loadu_pd(reinterpret_cast<const double*>(&y));
    if (_mm_movemask_pd(_mm_cmpeq_pd(b, _mm_setzero_pd()))) return portable_divide(x, y);
    // For x = (a,b) and y = (c,d), one compensated product sum
    // gives c*c + d*d in lane 0 and ac + bd, bc - ad in lanes 2,3.
    const auto v = _mm256_insertf128_pd(_mm256_castpd128_pd256(b), a, 1);
    const auto ab = backend::avx2::magnitude(v);
    const auto w = _mm256_xor_pd(_mm256_permute_pd(v, 5), _mm256_set_pd(-0., 0., 0., 0.));
    const auto c = _mm256_broadcastsd_pd(b);
    const auto d = _mm256_broadcastsd_pd(_mm_unpackhi_pd(b, b));
    const auto dot = numeric::two_products<FusedProducts>(D4(v), D4(c), D4(w), D4(d));
    const auto inv = _mm_div_sd(_mm_set_sd(1.), _mm256_castpd256_pd128(dot.hi.v));
    const auto low = _mm256_cmp_pd(ab, _mm256_set1_pd(0x1p-200), _CMP_GE_OQ);
    const auto high = _mm256_cmp_pd(ab, _mm256_set1_pd(0x1p200), _CMP_LE_OQ);
    const auto range = _mm256_and_pd(low, high);
    const numeric::TwoProducts<D4> total{_mm256_permute4x64_pd(dot.hi.v, 0),
                                         _mm256_permute4x64_pd(dot.lo.v, 0), D4(0.)};
    const auto r = numeric::quotient_bounds<FusedProducts>(dot, total, D4(_mm256_broadcastsd_pd(inv)));
    const auto equal = _mm256_cmp_pd(r.lo.v, r.hi.v, _CMP_EQ_OQ);
    const auto nonzero = _mm256_cmp_pd(r.hi.v, _mm256_setzero_pd(), _CMP_NEQ_OQ);
    if (_mm256_movemask_pd(range) == 15 && (_mm256_movemask_pd(_mm256_and_pd(equal, nonzero)) & 12) == 12) {
        Complex<double> result;
        _mm_storeu_pd(reinterpret_cast<double*>(&result), _mm256_extractf128_pd(r.hi.v, 1));
        return result;
    }
    return portable_divide(x, y);
}
} // namespace radix::detail
