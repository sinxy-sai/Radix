#include "dispatch.hpp"
#include "backend/compensated.hpp"
#include <bit>
#include <immintrin.h>

namespace radix::backend::avx512 {
namespace {

using V = __m512d;

RADIX_KERNEL_INLINE V c(double x) noexcept { return _mm512_set1_pd(x); }
RADIX_KERNEL_INLINE V product(V x, V y) noexcept { return _mm512_mul_pd(x, y); }
RADIX_KERNEL_INLINE V nearest(V x) noexcept {
    return _mm512_roundscale_pd(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
}

// Pair consecutive coefficients so independent FMAs can run together.
RADIX_KERNEL_INLINE V pair(V x, double a, double b) noexcept {
    return _mm512_fmadd_pd(x, c(b), c(a));
}

RADIX_KERNEL_INLINE V exponential(V x) noexcept {
    const auto k = nearest(product(x, c(0x1.71547652b82fep+0)));
    auto r = _mm512_fnmadd_pd(k, c(0x1.62e42fefa39efp-1), x);
    r = _mm512_fnmadd_pd(k, c(0x1.abc9e3b39803fp-56), r);
    const auto z = product(r, r);
    const auto w = product(z, z);
    const auto p = _mm512_fmadd_pd(z, pair(r, 1./2, 1./6), pair(r, 1., 1.));
    const auto q = _mm512_fmadd_pd(z, pair(r, 1./720, 1./5040), pair(r, 1./24, 1./120));
    const auto s = _mm512_fmadd_pd(z, pair(r, 1./3628800, 1./39916800), pair(r, 1./40320, 1./362880));
    const auto tail = _mm512_fmadd_pd(w, c(1./479001600), s);
    return _mm512_scalef_pd(_mm512_fmadd_pd(w, _mm512_fmadd_pd(w, tail, q), p), k);
}

RADIX_KERNEL_INLINE V sine(V r, V z, V w) noexcept {
    const auto p = _mm512_fmadd_pd(w, pair(z, 1./120, -1./5040), pair(z, 1., -1./6));
    const auto q = _mm512_fmadd_pd(w, pair(z, 1./6227020800., -1./1307674368000.),
                                  pair(z, 1./362880, -1./39916800));
    const auto tail = pair(z, 1./355687428096000., -1./121645100408832000.);
    const auto z4 = product(w, w);
    return product(r, _mm512_fmadd_pd(z4, _mm512_fmadd_pd(z4, tail, q), p));
}

RADIX_KERNEL_INLINE V cosine(V z, V w) noexcept {
    const auto p = _mm512_fmadd_pd(w, pair(z, 1./24, -1./720), pair(z, 1., -.5));
    const auto q = _mm512_fmadd_pd(w, pair(z, 1./479001600, -1./87178291200.),
                                  pair(z, 1./40320, -1./3628800));
    const auto tail = pair(z, 1./20922789888000., -1./6402373705728000.);
    const auto z4 = product(w, w);
    return _mm512_fmadd_pd(z4, _mm512_fmadd_pd(z4, tail, q), p);
}

template<Op Kernel>
RADIX_KERNEL_INLINE V circular(V x, V& radius, __mmask8& valid) noexcept {
    // The low bit of the biased nearest integer selects the sign.
    // Tangent cancels both signs and shares the reduced powers.
    const auto bias = c(math::rounding_bias);
    const auto code = _mm512_fmadd_pd(x, c(0x1.45f306dc9c883p-2), bias);
    const auto n = _mm512_sub_pd(code, bias);
    auto r = _mm512_fnmadd_pd(n, c(0x1.921fb54442d18p+1), x);
    r = _mm512_fnmadd_pd(n, c(0x1.1a62633145c07p-53), r);
    const auto z = product(r, r);
    const auto w = product(z, z);
    if constexpr (Kernel == Op::tan) {
        const auto denom = cosine(z, w);
        valid &= _mm512_cmp_pd_mask(_mm512_abs_pd(denom), c(0x1p-20), _CMP_GE_OQ);
        const auto inv = _mm512_maskz_div_pd(valid, c(1.), denom);
        const auto v = product(sine(r, z, w), inv);
        // For numerator and denominator errors <= e, the quotient
        // error is bounded by e*(1+|v|)/(|denom|-e), plus rounding.
        radius = product(product(_mm512_abs_pd(inv), c(0x1p-42)),
                         _mm512_add_pd(c(1.), _mm512_abs_pd(v)));
        return v;
    } else {
        const auto v = Kernel == Op::cos ? cosine(z, w) : sine(r, z, w);
        const auto sign = _mm512_slli_epi64(_mm512_castpd_si512(code), 63);
        return _mm512_castsi512_pd(_mm512_xor_si512(_mm512_castpd_si512(v), sign));
    }
}

// |r| < .347 for exp, |r| < 1.571 for sin/cos. Degree 12, 19 and
// 18 truncation errors are below 4e-15. The wider 2^-44 guard includes
// reduction, polynomial rounding and the two endpoint operations.
// Reject a lane unless both endpoints round to the same binary32 bits.
template<Op Kernel>
std::size_t evaluate(VectorView<float> input, std::span<float> out, Unary<float> fallback) noexcept {
    constexpr bool exp = Kernel == Op::exp;
    const auto end = input.size() / 8 * 8;
    for (std::size_t i = 0; i < end; i += 8) {
        const auto x = _mm512_cvtps_pd(_mm256_loadu_ps(input.data() + i));
        auto valid = _mm512_cmp_pd_mask(_mm512_abs_pd(x), c(exp ? 87. : 0x1p20), _CMP_LE_OQ);
        const auto a = _mm512_maskz_mov_pd(valid, x);
        auto radius = c(0x1p-44);
        const auto value = exp ? exponential(a) : circular<Kernel>(a, radius, valid);
        if constexpr (exp) radius = product(value, radius);
        const auto lo = _mm512_cvtpd_ps(_mm512_sub_pd(value, radius));
        const auto hi = _mm512_cvtpd_ps(_mm512_add_pd(value, radius));
        const auto same = _mm256_cmpeq_epi32(_mm256_castps_si256(lo), _mm256_castps_si256(hi));
        unsigned retry = 255u ^ (valid & _mm256_movemask_ps(_mm256_castsi256_ps(same)));
        _mm256_storeu_ps(out.data() + i, lo);
        while (retry) {
            const auto j = i + std::countr_zero(retry);
            out[j] = fallback(input[j]);
            retry &= retry - 1;
        }
    }
    return end;
}

}  // namespace

std::size_t float_prefix(Op op, VectorView<float> input, std::span<float> out, Unary<float> fallback) noexcept {
    switch (op) {
        case Op::exp: return evaluate<Op::exp>(input, out, fallback);
        case Op::sin: return evaluate<Op::sin>(input, out, fallback);
        case Op::cos: return evaluate<Op::cos>(input, out, fallback);
        case Op::tan: return evaluate<Op::tan>(input, out, fallback);
        default: return 0;
    }
}

}  // namespace radix::backend::avx512
