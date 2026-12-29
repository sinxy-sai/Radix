#include "core/backend/simd/complex4.hpp"
#include "avx2/complex_pair.hpp"
#include "single/avx2.hpp"
#include "single/complex_rotation.hpp"

namespace radix::elementary::detail {
namespace rotation {
template <ComplexOp K> RotationResult fused(Complex<double> z) noexcept {
    if constexpr (tangent<K>)
        return paired_tangent<K>(z);
    else if constexpr (!exponential_rotation<K>)
        return paired_rotation<K>(z);
    else
        return scalar<K, Fma>(z);
}
template <ComplexOp K> SingleRotation fused(Complex<float> z) noexcept {
    return single<K, Fma>(z);
}
} // namespace rotation

template <ComplexOp K>
std::size_t rotation256(const Complex<float>* x, Complex<float>* out, Complex<float>* second,
                        std::size_t count) noexcept {
    using backend::avx2::Complex4;
    using namespace rotation;
    std::size_t i = 0;
    for (; i + 4 <= count; i += 4) {
        const auto z = Complex4::load(x + i);
        D4 v[4];
        unsigned mask = single_values<K, backend::avx2::Float4<Fma>>(z.real, z.imag, v);
        Complex<float> saved[4];
        if (mask) z.store(saved);
        Complex4{v[0], v[1]}.store(out + i);
        if constexpr (K == ComplexOp::sincos) Complex4{v[2], v[3]}.store(second + i);
        while (mask) {
            const auto j = Complex4::first<Complex<float>>(mask);
            const auto result = retry_single<K>(saved[j]);
            out[i + j] = result.first;
            if constexpr (K == ComplexOp::sincos) second[i + j] = result.second;
            mask &= mask - 1;
        }
    }
    return i;
}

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
                const auto v = fused<K>(x[k]);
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
            const auto p = phases(argument<K, Fma>(D4{_mm256_and_pd(y.v, valid)}));
            const auto near_zero = _mm256_cmp_pd(_mm256_min_pd(magnitude(p.sine.hi), magnitude(p.cosine.hi)),
                                                 D4{0x1p-14}.v, _CMP_LT_OQ);
            mask |= _mm256_movemask_pd(
                _mm256_and_pd(near_zero, _mm256_cmp_pd(magnitude(y), D4{1.}.v, _CMP_GT_OQ)));
            products<K, Fma>(p, factors<K>(D4{_mm256_and_pd(a.v, valid)}), v, check);
            // Arithmetic on the low words can turn a negative zero into
            // positive zero. Restore the sign from the real derivative.
            if constexpr (!tangent<K>) {
                if (!_mm256_movemask_pd(axis)) return;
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
            const auto j = Complex4::first<Complex<double>>(mask);
            const auto result = fused<K>(saved[j]);
            out[i + j] = result.first;
            if constexpr (K == ComplexOp::sincos) second[i + j] = result.second;
            mask &= mask - 1;
        }
    }
    return i;
}
#define RADIX_ROTATION256(op)                                                                                \
    template SingleRotation rotation::fused<ComplexOp::op>(Complex<float>) noexcept;                         \
    template std::size_t rotation256<ComplexOp::op>(const Complex<float>*, Complex<float>*, Complex<float>*, \
                                                    std::size_t) noexcept;                                   \
    template RotationResult rotation::fused<ComplexOp::op>(Complex<double>) noexcept;                        \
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
