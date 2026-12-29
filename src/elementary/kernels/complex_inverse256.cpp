#include "core/backend/simd/complex4.hpp"
#include "fma_ops.hpp"
#include "avx2/angles.hpp"
#include "single/avx2.hpp"
#include "elementary/complex/inverse.hpp"

namespace radix::elementary::detail::inverse_complex {
namespace {
using backend::avx2::Complex4;
using backend::avx2::D4;
using backend::avx2::select;
using Fma = backend::math::Fused;
using Pair4 = Split<D4>;

struct Vector : Fma {
    static bool regular(D4 x, D4 y) noexcept {
        const auto ok = _mm256_or_pd(_mm256_cmp_pd(y.v, D4{min_ordinate}.v, _CMP_GE_OQ),
                                     _mm256_cmp_pd(x.v, D4{outer_axis}.v, _CMP_GE_OQ));
        return _mm256_movemask_pd(ok) == 15;
    }
    static D4 root(D4 x) noexcept { return _mm256_sqrt_pd(x.v); }
    static __m256d negative(D4 x) noexcept { return _mm256_cmp_pd(x.v, D4{0.}.v, _CMP_LT_OQ); }
    static Pair4 choose(__m256d m, Pair4 a, Pair4 b) noexcept { return backend::avx2::choose(m, a, b); }
    static D4 with_sign(D4 a, D4 x) noexcept { return backend::avx2::copy_sign(a, x); }
};

RADIX_KERNEL_INLINE unsigned logarithm(Pair4 t, D4& result) noexcept {
    const auto s = math::sum(t.hi, D4{1.});
    const Pair4 a{s.hi, s.lo + t.lo};
    auto l = backend::avx2::log_positive<Fma, false, false>(a.hi);
    const auto tiny = _mm256_cmp_pd(t.hi.v, D4{0x1p-8}.v, _CMP_LE_OQ);
    D4 low = a.lo;
    if (_mm256_movemask_pd(tiny)) {
        const D4 r = _mm256_and_pd(t.hi.v, tiny);
        l = backend::avx2::choose(tiny, math::log_reduced<Fma, true>(r, D4{0.}, D4{0.}), l);
        low = select(tiny, t.lo, low);
    }
    const auto bounds = backend::grid::enclose<Fma>(Pair4{l.hi, l.lo + low / a.hi}, l.hi, 0x1p-63);
    result = bounds.lower;
    return backend::avx2::uncertain(bounds);
}
} // namespace

template <Op K, ComplexScalar T> T fused(T z) noexcept {
    return scalar<K, Fma>(z);
}

template <Op K, ComplexScalar T> void batch(const T* x, T* out, std::size_t n) noexcept {
    std::size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const auto z = Complex4::load(x + i);
        const D4 sx = swap_axes<K> ? z.imag : z.real;
        const D4 a = magnitude(sx), b = magnitude(swap_axes<K> ? z.real : z.imag);
        const auto valid = [](D4 t) {
            return _mm256_and_pd(_mm256_cmp_pd(t.v, D4{minimum}.v, _CMP_GE_OQ),
                                 _mm256_cmp_pd(t.v, D4{maximum}.v, _CMP_LE_OQ));
        };
        const auto ok = _mm256_and_pd(valid(a), valid(b));
        unsigned mask = _mm256_movemask_pd(ok) ^ 15;
        if (mask == 15) {
            for (std::size_t j = i; j < i + 4; ++j) out[j] = exceptional<K>(x[j]);
            continue;
        }
        const D4 px = select(ok, a, .5), py = select(ok, b, .5), ps = select(ok, sx, .5);
        D4 r, im;
        if constexpr (std::same_as<T, Complex<float>>) {
            using S = backend::avx2::Float4<Fma>;
            const auto [angle, log] = widened<K, S>(px, py, ps);
            mask |= S::uncertain(angle * (1. - single_guard), angle * (1. + single_guard));
            mask |= S::uncertain(log * (1. - single_guard), log * (1. + single_guard));
            const auto pair = apply_signs<K, S>(z.real, z.imag, angle, log);
            r = pair.first;
            im = pair.second;
        } else {
            const auto [u, v, w] = reduce<K, Vector>(px, py, ps);
            D4 angle, log;
            mask |= backend::avx2::angle<Op::atan2, Fma, Op::log, true>(u.hi, v.hi, angle, v.lo, u.lo);
            mask |= logarithm(w, log);
            const auto pair = components<K, Vector, false>(z.real, z.imag, angle, log);
            r = pair.first;
            im = pair.second;
        }
        T saved[4];
        if (mask) z.store(saved);
        Complex4{r, im}.store(out + i);
        while (mask) {
            // Native unpacking swaps the two middle binary64 lanes.
            const auto j = Complex4::first<T>(mask);
            out[i + j] = scalar<K, Fma>(saved[j]);
            mask &= mask - 1;
        }
    }
    for (; i < n; ++i) out[i] = scalar<K, Fma>(x[i]);
}

#define RADIX_INVERSE_IMPL(name, T)                                                                          \
    template Complex<T> fused<Op::name>(Complex<T>) noexcept;                                                \
    template void batch<Op::name>(const Complex<T>*, Complex<T>*, std::size_t) noexcept
#define RADIX_INVERSE(name)                                                                                  \
    RADIX_INVERSE_IMPL(name, float);                                                                         \
    RADIX_INVERSE_IMPL(name, double)
RADIX_INVERSE(asin);
RADIX_INVERSE(acos);
RADIX_INVERSE(atan);
RADIX_INVERSE(asinh);
RADIX_INVERSE(acosh);
RADIX_INVERSE(atanh);
#undef RADIX_INVERSE
#undef RADIX_INVERSE_IMPL
} // namespace radix::elementary::detail::inverse_complex
