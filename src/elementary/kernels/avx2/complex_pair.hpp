#pragma once
#include "complex_rotation.hpp"
#include "elementary/complex/rotation.hpp"

namespace radix::elementary::detail::rotation {

inline constexpr double rotation_guard = 0x1p-61;
inline constexpr double tangent_guard = 0x1p-62;

// Lanes are sin, sinh, cos, cosh. Swapping the halves and negating the
// derivative of cos turns one table lookup into both Taylor coefficients.
RADIX_KERNEL_INLINE Split<D4> directions(double y, double a) noexcept {
    const auto code = y * (math::two_over_pi * 256.) + math::rounding_bias;
    const auto index = std::bit_cast<std::uint64_t>(code);
    const auto cell = a * 32. + math::rounding_bias;
    const auto row = std::bit_cast<std::uint64_t>(cell) & 511;
    const auto t = math::subtract_quadrants(y, (code - math::rounding_bias) * (1. / 256));
    const auto h = a - (cell - math::rounding_bias) * (1. / 32);
    __m256d table;
    static_assert(sizeof(backend::tables::Rotation) == sizeof(table));
    std::memcpy(&table, &backend::tables::rotations[index & 511], sizeof(table));
    const auto angle = _mm256_xor_pd(table, _mm256_set1_pd(std::bit_cast<double>((index >> 9) << 63)));
    const auto hyp = _mm256_permute4x64_pd(_mm256_loadu_pd(backend::tables::sinh_cosh_grid + row * 4), 0xd8);
    const D4 f = _mm256_unpacklo_pd(angle, hyp), fl = _mm256_unpackhi_pd(angle, hyp);
    const auto derivative = [](D4 v) -> D4 {
        return _mm256_xor_pd(_mm256_permute2f128_pd(v.v, v.v, 1), _mm256_setr_pd(0., 0., -0., 0.));
    };
    const auto g = derivative(f), gl = derivative(fl);
    const D4 r = _mm256_setr_pd(t.hi, h, t.hi, h), dl = _mm256_setr_pd(t.lo, 0., t.lo, 0.);
    const D4 signed_r = _mm256_xor_pd(r.v, _mm256_setr_pd(-0., 0., -0., 0.));
    const D4 z = r * signed_r;
    const auto odd = Fma::madd(z, Fma::madd(z, D4{1. / 362880}, D4{1. / 5040}), D4{1. / 120});
    const auto even = Fma::madd(z, Fma::madd(z, D4{1. / 40320}, D4{1. / 720}), D4{1. / 24});
    const auto ds = Fma::madd(r * z, Fma::madd(z, odd, D4{1. / 6}), dl);
    // Keep the residuals of the first two terms. The same Taylor
    // coefficients apply to both grids with opposite signs of z.
    const D4 p = g * r;
    const auto sum = math::fast_sum(f, p);
    const auto second = math::add_product<Fma>(sum.hi, f, z * .5);
    const auto linear = Fma::madd(gl, r, fl) + Fma::residual(g, r, p);
    const auto quad = Fma::madd(f, Fma::residual(r, signed_r, z), fl * z) * .5;
    const auto rest = Fma::madd(g, ds, (z * z * f) * even);
    return math::fast_sum(second.hi, (sum.lo + second.lo) + ((linear + quad) + rest));
}

template <ComplexOp K> RADIX_KERNEL_INLINE RotationResult paired_tangent(Complex<double> z) noexcept {
    const double x = imaginary_phase<K> ? z.real() : z.imag();
    const double y = imaginary_phase<K> ? z.imag() : z.real();
    const auto a = std::abs(y), b = std::abs(x);
    if (!(a >= 0x1p-180 && a <= 2048. && b >= 0x1p-180 && b <= 4.)) return scalar<K, Fma>(z);
    // tan(y+i*x) has numerators sin(2*y), sinh(2*x) and the shared
    // denominator cos(2*y)+cosh(2*x). Use squares near a pole.
    const auto phase = directions(y + y, b + b);
    const auto high = _mm256_castpd256_pd128(phase.hi.v);
    const auto low = _mm256_castpd256_pd128(phase.lo.v);
    const auto co = _mm256_extractf128_pd(phase.hi.v, 1);
    const auto cl = _mm256_extractf128_pd(phase.lo.v, 1);
    const auto c = _mm_cvtsd_f64(co), ch = _mm_cvtsd_f64(_mm_unpackhi_pd(co, co));
    const auto d = math::fast_sum(ch, c);
    if (d.hi < 0x1p-4 || (a > .25 && std::abs(_mm_cvtsd_f64(high)) < 0x1p-14)) return scalar<K, Fma>(z);
    const auto tail = d.lo + _mm_cvtsd_f64(_mm_add_sd(cl, _mm_unpackhi_pd(cl, cl)));
    const auto inv = 1. / d.hi;
    const auto q = _mm_mul_pd(high, _mm_set1_pd(inv));
    const auto error =
        _mm_add_pd(_mm_fnmadd_pd(q, _mm_set1_pd(d.hi), high), _mm_fnmadd_pd(q, _mm_set1_pd(tail), low));
    const auto correction = _mm_mul_pd(error, _mm_set1_pd(inv));
    // Bound cosh/d by 1+1/d. The numerator and denominator then
    // share one relative error budget, including near cancellation.
    const auto radius = _mm_set1_pd(tangent_guard * (1. + inv));
    const auto v = _mm_add_pd(q, _mm_fmadd_pd(q, radius, correction));
    const auto w = _mm_add_pd(q, _mm_fnmadd_pd(q, radius, correction));
    if (_mm_movemask_pd(_mm_cmpneq_pd(v, w))) return refine_products<K>(y, x);
    return {tangent_value<K>(_mm_cvtsd_f64(v), toggle_sign(_mm_cvtsd_f64(_mm_unpackhi_pd(v, v)), x, 0)), {}};
}

template <ComplexOp K> RADIX_KERNEL_INLINE RotationResult paired_rotation(Complex<double> z) noexcept {
    const double x = imaginary_phase<K> ? z.real() : z.imag();
    const double y = imaginary_phase<K> ? z.imag() : z.real();
    const auto a = std::abs(y), b = std::abs(x);
    if (!(a >= 0x1p-180 && a <= 4096. && b >= 0x1p-180 && b <= 8.)) return scalar<K, Fma>(z);
    const auto d = directions(y, b);
    const auto sine = _mm_cvtsd_f64(_mm256_castpd256_pd128(d.hi.v));
    const auto cosine = _mm_cvtsd_f64(_mm256_extractf128_pd(d.hi.v, 1));
    if (a > 1. && std::min(std::abs(sine), std::abs(cosine)) < 0x1p-14) return refine_products<K>(y, x);
    // Form sin*cosh, cos*sinh, cos*cosh and sin*sinh together. Only
    // the components selected by this operation can require a retry.
    const auto phase = [](D4 p) -> D4 { return _mm256_permute4x64_pd(p.v, _MM_SHUFFLE(0, 2, 2, 0)); };
    const auto scale = [](D4 p) -> D4 { return _mm256_permute4x64_pd(p.v, _MM_SHUFFLE(1, 3, 1, 3)); };
    const auto product =
        math::raw_product<Fma>(Split<D4>{phase(d.hi), phase(d.lo)}, Split<D4>{scale(d.hi), scale(d.lo)});
    const auto radius = product.hi * rotation_guard;
    const auto v = product.hi + (product.lo + radius), w = product.hi + (product.lo - radius);
    constexpr auto mask = K == ComplexOp::sincos ? 15 : K == ComplexOp::sin || K == ComplexOp::sinh ? 3 : 12;
    if (mask & _mm256_movemask_pd(_mm256_cmp_pd(v.v, w.v, _CMP_NEQ_UQ))) return refine_products<K>(y, x);
    double result[4];
    _mm256_storeu_pd(result, v.v);
    const auto s = toggle_sign(result[1], x, 0), c = toggle_sign(result[3], x, 0);
    if constexpr (K == ComplexOp::sin) return {{result[0], s}, {}};
    if constexpr (K == ComplexOp::sinh) return {{s, result[0]}, {}};
    if constexpr (K == ComplexOp::cos) return {{result[2], -c}, {}};
    if constexpr (K == ComplexOp::cosh) return {{result[2], c}, {}};
    return {{result[0], s}, {result[2], -c}};
}

} // namespace radix::elementary::detail::rotation
