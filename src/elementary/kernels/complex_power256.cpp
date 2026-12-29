#include "core/backend/simd/complex4.hpp"
#include "avx2/complex_rotation.hpp"
#include "avx2/angles.hpp"
#include "single/avx2.hpp"
#include "elementary/complex/power.hpp"

namespace radix::elementary::detail::complex_power {
using Fma = math::Fused;
using backend::avx2::D4;

// Use the first octant of the atan grid. Carry the residual of the
// ratio through atan(r) - atan(c) = atan((r-c)/(1+c*r)).
static RADIX_KERNEL_INLINE Split<D4> direction(D4 x, D4 y, D4 ax, D4 ay) noexcept {
    using namespace backend::avx2;
    const auto swap = _mm256_cmp_pd(ay.v, ax.v, _CMP_GT_OQ);
    const auto n = select(swap, ax, ay), d = select(swap, ay, ax);
    const D4 inv = 1. / d, q = n * inv;
    const D4 bias{math::rounding_bias / 128.};
    const D4 code = q + bias, c = code - bias;
    const auto bits = _mm256_and_si256(_mm256_castpd_si256(code.v), _mm256_set1_epi64x(255));
    const auto cell = load_pairs(backend::tables::atan_grid, _mm256_slli_epi64(bits, 1));
    const D4 correction = Fma::difference(n, q, d) * inv;
    auto den = math::add_product<Fma>(D4{1.}, c, q);
    den.lo = Fma::madd(c, correction, den.lo);
    const auto r = math::raw_quotient<Fma>(Split<D4>{q - c, correction}, den);
    const D4 z = r.hi * r.hi;
    const D4 p = Fma::madd(z, D4{1. / 5}, D4{-1. / 3});
    const D4 b = Fma::madd(z, D4{1. / 9}, D4{-1. / 7});
    const auto s = math::sum(cell.head, r.hi);
    const D4 tail = Fma::madd(r.hi * z, Fma::madd(z * z, b, p), r.lo + cell.tail);
    const auto v = math::fast_sum(s.hi, s.lo + tail);
    const D4 units = select(swap, 1., select(x.v, 2., 0.));
    const auto reverse = _mm256_xor_pd(swap, x.v);
    const auto t = math::offset(units, choose(reverse, negate(v), v));
    return choose(y.v, negate(t), t);
}

template <ComplexScalar T> T fused(T z, T w) noexcept {
    return scalar<Fma>(z, w);
}

template <ComplexScalar T>
void batch(VectorView<T> x, VectorView<T> y, T* out, std::size_t start, std::size_t n) noexcept {
    using namespace backend::avx2;
    const auto slow = [&](std::size_t j) {
        out[j] = scalar<Fma>(x[x.size() == 1 ? 0 : j], y[y.size() == 1 ? 0 : j]);
    };
    auto i = start;
    for (; i + 4 <= start + n; i += 4) {
        const auto z = Complex4::read(x, i), w = Complex4::read(y, i);
        const D4 ax = magnitude(z.real), ay = magnitude(z.imag);
        const auto ordinary = [](D4 v) {
            return _mm256_and_pd(_mm256_cmp_pd(v.v, D4{minimum}.v, _CMP_GE_OQ),
                                 _mm256_cmp_pd(v.v, D4{maximum}.v, _CMP_LE_OQ));
        };
        auto ok = _mm256_and_pd(ordinary(ax), ordinary(ay));
        ok = _mm256_and_pd(ok, _mm256_cmp_pd(magnitude(w.real), D4{bound}.v, _CMP_LE_OQ));
        ok = _mm256_and_pd(ok, _mm256_cmp_pd(magnitude(w.imag), D4{bound}.v, _CMP_LE_OQ));
        const auto zero = _mm256_cmp_pd(_mm256_or_pd(w.real.v, w.imag.v), D4{0.}.v, _CMP_EQ_OQ);
        ok = _mm256_andnot_pd(zero, ok);
        unsigned mask = _mm256_movemask_pd(ok) ^ 15;
        if (mask == 15) {
            for (auto j = i; j < i + 4; ++j) slow(j);
            continue;
        }
        const auto evaluate = [&]() {
            if constexpr (std::same_as<T, Complex<float>>) {
                return widened<Float4<Fma>>(select(ok, z.real, 1.), select(ok, z.imag, 1.),
                                            select(ok, w.real, 1.), select(ok, w.imag, 1.), mask);
            } else {
                const D4 u = select(ok, ax, 1.), v = select(ok, ay, 1.);
                const auto norm = square_radius<false, Fma>(u, v);
                const auto log = backend::avx2::log_positive<Fma, true, false>(norm.hi);
                const auto arg = direction(z.real, z.imag, u, v);
                const auto e = reduce<Fma>(norm, log, arg, select(ok, w.real, 1.), select(ok, w.imag, 1.));
                const D4 a = magnitude(e.scale.hi), b = magnitude(e.phase.hi);
                const auto normal = _mm256_and_pd(_mm256_cmp_pd(a.v, D4{scale_limit}.v, _CMP_LE_OQ),
                                                  _mm256_cmp_pd(b.v, D4{phase_limit}.v, _CMP_LE_OQ));
                mask |= _mm256_movemask_pd(normal) ^ 15;
                const auto p = rotation::phases(
                    Split<D4>{select(normal, e.phase.hi, 0.), select(normal, e.phase.lo, 0.)});
                const auto f = rotation::factors<ComplexOp::exp>(select(normal, e.scale.hi, 0.));
                const D4 weight = 1. + a + b;
                return products<Fma>(e, p, f.first, weight, [&](D4 lo, D4 hi) {
                    mask |= _mm256_movemask_pd(_mm256_cmp_pd(lo.v, hi.v, _CMP_NEQ_UQ));
                });
            }
        };
        const auto [re, im] = evaluate();
        T saved_x[4], saved_y[4];
        if (mask) {
            z.store(saved_x);
            w.store(saved_y);
        }
        Complex4{re, im}.store(out + i);
        while (mask) {
            const auto j = Complex4::first<T>(mask);
            out[i + j] = scalar<Fma>(saved_x[j], saved_y[j]);
            mask &= mask - 1;
        }
    }
    for (; i < start + n; ++i) slow(i);
}

#define RADIX_POWER_IMPL(T)                                                                                  \
    template Complex<T> fused(Complex<T>, Complex<T>) noexcept;                                              \
    template void batch(VectorView<Complex<T>>, VectorView<Complex<T>>, Complex<T>*, std::size_t,            \
                        std::size_t) noexcept
RADIX_POWER_IMPL(float);
RADIX_POWER_IMPL(double);
#undef RADIX_POWER_IMPL
} // namespace radix::elementary::detail::complex_power
