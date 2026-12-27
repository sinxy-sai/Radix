#include "core/backend/simd/complex4.hpp"
#include "fma_ops.hpp"
#include "complex_rotation.hpp"
#include "avx2/hyperbolic.hpp"

#include <cstring>

namespace radix::elementary::detail {
namespace rotation {
using backend::avx2::D4;
using Fma = math::Fused;

static inline Split<D4> flip(Split<D4> value, __m256d sign) noexcept {
    return {_mm256_xor_pd(value.hi.v, sign), _mm256_xor_pd(value.lo.v, sign)};
}

template <ComplexOp K> RADIX_KERNEL_INLINE Parts<D4> phases(D4 y) noexcept {
    const auto p = argument<K, Fma>(y);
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
} // namespace rotation

template <ComplexOp K>
std::size_t rotation256(const Complex<double>* x, Complex<double>* out, Complex<double>* second,
                        std::size_t count) noexcept {
    using backend::avx2::Complex4;
    using namespace rotation;
    std::size_t i = 0;
    for (; i + 4 <= count; i += 4) {
        const auto z = Complex4::load(x + i);
        const auto y = imaginary_phase<K> ? z.imag : z.real;
        const auto a = imaginary_phase<K> ? z.real : z.imag;
        const auto axis = _mm256_cmp_pd(z.imag.v, _mm256_setzero_pd(), _CMP_EQ_OQ);
        const auto normal = [](D4 x) { return _mm256_cmp_pd(magnitude(x), D4{0x1p-180}.v, _CMP_GE_OQ); };
        auto valid = _mm256_and_pd(_mm256_cmp_pd(magnitude(y), D4{4096.}.v, _CMP_LE_OQ),
                                   _mm256_cmp_pd(magnitude(a), D4{max_scale<K>}.v, _CMP_LE_OQ));
        if constexpr (tangent<K>)
            valid = _mm256_and_pd(valid, normal(z.imag));
        else
            valid = _mm256_and_pd(valid, _mm256_or_pd(normal(z.imag), axis));
        if constexpr (!exponential_rotation<K>) valid = _mm256_and_pd(valid, normal(z.real));
        unsigned mask = _mm256_movemask_pd(valid) ^ 15;
        if (mask == 15) {
            for (std::size_t k = i; k < i + 4; k++) {
                const auto v = rotation64<K>(x[k]);
                out[k] = v.first;
                if constexpr (K == ComplexOp::sincos) second[k] = v.second;
            }
            continue;
        }
        D4 v[4];
        const auto check = [&](D4 l, D4 h) {
            mask |= _mm256_movemask_pd(_mm256_cmp_pd(l.v, h.v, _CMP_NEQ_UQ));
        };
        const auto regular = [&] {
            const auto p = phases<K>(_mm256_and_pd(y.v, valid));
            const auto near_zero = _mm256_cmp_pd(_mm256_min_pd(magnitude(p.sine.hi), magnitude(p.cosine.hi)),
                                                 D4{0x1p-14}.v, _CMP_LT_OQ);
            mask |= _mm256_movemask_pd(
                _mm256_and_pd(near_zero, _mm256_cmp_pd(magnitude(y), D4{1.}.v, _CMP_GT_OQ)));
            products<K, Fma>(p, factors<K>(D4{_mm256_and_pd(a.v, valid)}), v, check);
            // Arithmetic on the low words can turn a negative zero into
            // positive zero. Restore the sign from the real derivative.
            if (!tangent<K> && _mm256_movemask_pd(axis)) {
                const auto restore = [&](int i, D4 derivative) {
                    const auto sign = _mm256_and_pd(derivative.v, _mm256_set1_pd(-0.));
                    v[i] = backend::avx2::select(axis, _mm256_xor_pd(z.imag.v, sign), v[i]);
                };
                if constexpr (K == ComplexOp::cosh)
                    restore(1, z.real);
                else if constexpr (K == ComplexOp::sin || K == ComplexOp::sincos)
                    restore(1, p.cosine.hi);
                else if constexpr (K != ComplexOp::cos)
                    restore(1, D4{1.});
                if constexpr (K == ComplexOp::cos || K == ComplexOp::sincos)
                    restore(K == ComplexOp::cos ? 1 : 3, D4{0.} - p.sine.hi);
            }
        };
        if constexpr (K == ComplexOp::expm1) {
            const auto maxarg = _mm256_max_pd(magnitude(a), magnitude(y));
            if (!mask && !_mm256_movemask_pd(axis) &&
                backend::avx2::all(_mm256_cmp_pd(maxarg, D4{rotation::short_limit}.v, _CMP_LE_OQ)))
                small_expm1<Fma>(a, y, D4{magnitude(a)}, v, check);
            else
                regular();
        } else
            regular();
        // Either output may alias x. Preserve the original packet for repairs.
        Complex<double> saved[4];
        if (mask) z.store(saved);
        Complex4{v[0], v[1]}.store(out + i);
        if constexpr (K == ComplexOp::sincos) Complex4{v[2], v[3]}.store(second + i);
        while (mask) {
            constexpr unsigned order[]{0, 2, 1, 3};
            const auto j = order[std::countr_zero(mask)];
            const auto result = rotation64<K>(saved[j]);
            out[i + j] = result.first;
            if constexpr (K == ComplexOp::sincos) second[i + j] = result.second;
            mask &= mask - 1;
        }
    }
    return i;
}
#define RADIX_ROTATION256(op)                                                                                \
    template std::size_t rotation256<ComplexOp::op>(const Complex<double>*, Complex<double>*,                \
                                                    Complex<double>*, std::size_t) noexcept
RADIX_ROTATION256(exp);
RADIX_ROTATION256(exp2);
RADIX_ROTATION256(expm1);
RADIX_ROTATION256(sin);
RADIX_ROTATION256(cos);
RADIX_ROTATION256(sinh);
RADIX_ROTATION256(cosh);
RADIX_ROTATION256(tan);
RADIX_ROTATION256(tanh);
RADIX_ROTATION256(sincos);
#undef RADIX_ROTATION256
} // namespace radix::elementary::detail
