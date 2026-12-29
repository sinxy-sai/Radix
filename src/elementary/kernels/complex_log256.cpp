#include "fma_ops.hpp"
#include "single/avx2.hpp"
#include "core/backend/simd/complex4.hpp"
#include "elementary/complex/log.hpp"
#include "avx2/angles.hpp"

namespace radix::elementary::detail {
using backend::Op;
using backend::avx2::D4;
using Ops = backend::math::Fused;

template <Op K, ComplexScalar T> T fused_log(T z) noexcept {
    return log_value<K, Ops>(z);
}

template <Op K> void float_logs(const Complex<float>* x, Complex<float>* out, std::size_t n) noexcept {
    using backend::avx2::Complex4;
    std::size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const auto z = Complex4::load(x + i);
        unsigned mask = 0;
        const auto [r, phase] = float_complex_log<K, backend::avx2::Float4<Ops>>(z.real, z.imag, mask);
        Complex<float> saved[4];
        if (mask) z.store(saved);
        Complex4{r, phase}.store(out + i);
        while (mask) {
            const auto j = Complex4::first<Complex<float>>(mask);
            out[i + j] = log_value<K, Ops>(saved[j]);
            mask &= mask - 1;
        }
    }
    for (; i < n; ++i) out[i] = log_value<K, Ops>(x[i]);
}

template <Op K> void log_angles(const double* x, const double* y, double* out, std::size_t n) noexcept {
    std::size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const D4 a = _mm256_loadu_pd(x + i), b = _mm256_loadu_pd(y + i);
        D4 value{0.};
        unsigned mask;
        if constexpr (K == Op::log1p) {
            const auto u = numeric::sum(a, D4{1.});
            mask = backend::avx2::angle<Op::atan2, Ops, K>(b, u.hi, value, u.lo);
        } else
            mask = backend::avx2::angle<Op::atan2, Ops, K>(b, a, value);
        _mm256_storeu_pd(out + i, value.v);
        while (mask) {
            const auto j = i + std::countr_zero(mask);
            out[j] = log_angle<K>(x[j], y[j]);
            mask &= mask - 1;
        }
    }
    for (; i < n; ++i) out[i] = log_angle<K>(x[i], y[i]);
}

#define RADIX_LOG_ANGLES(name)                                                                               \
    template void log_angles<Op::name>(const double*, const double*, double*, std::size_t) noexcept
RADIX_LOG_ANGLES(log1p);
RADIX_LOG_ANGLES(log2);
RADIX_LOG_ANGLES(log10);
#undef RADIX_LOG_ANGLES

template <Op K> void log_radii(const double* x, const double* y, double* r, std::size_t count) noexcept {
    std::size_t i = 0;
    for (; i + 4 <= count; i += 4) {
        const D4 a = _mm256_loadu_pd(x + i), b = _mm256_loadu_pd(y + i);
        const auto squared = square_radius<K == Op::log1p, Ops>(a, b);
        const auto v = squared.hi;
        const auto low = _mm256_cmp_pd(v.v, _mm256_set1_pd(0x1p-990), _CMP_NGE_UQ);
        const auto high = _mm256_cmp_pd(v.v, _mm256_set1_pd(0x1p990), _CMP_NLE_UQ);
        const auto unit = _mm256_cmp_pd(magnitude(v - 1.), _mm256_set1_pd(radius_limit), _CMP_LE_OQ);
        const auto repair = _mm256_or_pd(_mm256_or_pd(low, high), unit);
        unsigned mask = _mm256_movemask_pd(repair);
        const auto safe = backend::avx2::select(repair, 1., v);
        const auto l = backend::avx2::log_positive<Ops, false>(safe);
        const auto result = radius_result<K, Ops, D4>({safe, squared.lo}, l.value);
        // Include the series remainder and the residual of the
        // squared radius in the endpoint test, before the exact /2.
        const D4 weight = Ops::madd(D4{magnitude(result.hi)}, D4{0x1p-21}, l.square);
        const auto bounds = backend::grid::enclose<Ops>(result, weight, 0x1p-48);
        mask |= backend::avx2::uncertain(bounds);
        _mm256_storeu_pd(r + i, (bounds.lower * .5).v);
        if (mask) {
            alignas(32) double values[4];
            _mm256_store_pd(values, v.v);
            for (unsigned j = 0; j < 4; ++j)
                if (mask & (1u << j)) r[i + j] = unusual_radius<K>(x[i + j], y[i + j], values[j]);
        }
    }
    for (; i < count; ++i) r[i] = log_radius<K, Ops>(x[i], y[i]);
}

#define RADIX_RADII(name)                                                                                    \
    template void float_logs<Op::name>(const Complex<float>*, Complex<float>*, std::size_t) noexcept;        \
    template Complex<float> fused_log<Op::name>(Complex<float>) noexcept;                                    \
    template Complex<double> fused_log<Op::name>(Complex<double>) noexcept;                                  \
    template void log_radii<Op::name>(const double*, const double*, double*, std::size_t) noexcept
RADIX_RADII(log);
RADIX_RADII(log1p);
RADIX_RADII(log2);
RADIX_RADII(log10);
#undef RADIX_RADII
} // namespace radix::elementary::detail
