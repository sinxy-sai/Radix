#include "complex_precision.hpp"
#include "core/backend/simd/complex8.hpp"
#include "complex_binary.hpp"
#include "core/backend/simd/real512.hpp"

#include <bit>
#include <cstdint>

namespace radix::arithmetic::detail {

namespace {
using backend::Op;
template <Real R> struct Lanes : backend::avx512::RealLanes<R> {
    using V = typename backend::avx512::RealLanes<R>::V;
    static V repeat(Complex<R> z) noexcept {
        if constexpr (std::same_as<R, float>)
            return _mm512_castsi512_ps(_mm512_set1_epi64(std::bit_cast<std::int64_t>(z)));
        else
            return _mm512_set4_pd(z.imag(), z.real(), z.imag(), z.real());
    }
};
} // namespace

template <backend::Op Kind, ComplexScalar T>
std::size_t binary512(VectorView<T> x, VectorView<T> y, std::span<T> out) noexcept {
    return ComplexBinary<Lanes<typename T::value_type>, Kind, T>::run(x, y, out);
}

#define RADIX_COMPLEX512(T)                                                                                  \
    template std::size_t binary512<Op::add>(VectorView<T>, VectorView<T>, std::span<T>) noexcept;            \
    template std::size_t binary512<Op::subtract>(VectorView<T>, VectorView<T>, std::span<T>) noexcept;
RADIX_COMPLEX512(Complex<float>);
RADIX_COMPLEX512(Complex<double>);
#undef RADIX_COMPLEX512
namespace {
using backend::avx512::D8;
struct Eight {
    using Packet = backend::avx512::Complex8;
    using Lanes = backend::avx512::RealLanes<double>;
    static D8 fma(D8 x, D8 y, D8 z) noexcept { return _mm512_fmadd_pd(x.v, y.v, z.v); }
    static D8 error(D8 a, D8 b, D8 p) noexcept { return _mm512_fmsub_pd(a.v, b.v, p.v); }
    static D8 residual(D8 a, D8 b, D8 p) noexcept { return _mm512_fnmadd_pd(a.v, b.v, p.v); }
    static D8 abs(D8 z) noexcept { return Lanes::abs(z.v); }
    static D8 negate(D8 z) noexcept { return Lanes::flip(z.v, Lanes::splat(-0.)); }
    static __mmask8 zeros(D8 x) noexcept { return _mm512_cmp_pd_mask(x.v, _mm512_setzero_pd(), _CMP_EQ_OQ); }
    static unsigned mask(__mmask8 m) noexcept { return m; }
    static __mmask8 exact_correction(D8 p, D8 q, D8 tail) noexcept {
        const auto minimum = _mm512_min_pd(abs(p).v, abs(q).v);
        return _mm512_mask_cmp_pd_mask(zeros(tail), minimum, _mm512_set1_pd(0x1p-900), _CMP_GE_OQ);
    }
    static bool all_zero(D8 x) noexcept { return zeros(x) == 255; }
    static __mmask8 either(__mmask8 a, __mmask8 b) noexcept { return a | b; }
    static D8 choose(__mmask8 m, D8 a, D8 b) noexcept { return _mm512_mask_blend_pd(m, b.v, a.v); }
    static unsigned invalid_axis(D8 a, D8 b, D8 c) noexcept {
        const auto finite = [](D8 x) {
            return _mm512_cmp_pd_mask(abs(x).v, _mm512_set1_pd(std::numeric_limits<double>::infinity()),
                                      _CMP_LT_OQ);
        };
        return 255 ^ (finite(a) & finite(b) & finite(c));
    }
    template <int Guard> static unsigned narrow(D8 x) noexcept {
        const auto v = Lanes::abs(x.v);
        const auto u = _mm512_castpd_si512(v);
        const auto start = _mm512_set1_epi64(std::bit_cast<std::int64_t>(0x1p-126));
        const auto span =
            _mm512_set1_epi64(std::bit_cast<std::int64_t>(0x1p556) - std::bit_cast<std::int64_t>(0x1p-126));
        const auto extreme = _mm512_cmp_epu64_mask(_mm512_sub_epi64(u, start), span, _MM_CMPINT_GE);
        if constexpr (!Guard) {
            const auto tail = _mm512_and_si512(u, _mm512_set1_epi64((1 << 29) - 1));
            const auto close = _mm512_cmpeq_epi64_mask(tail, _mm512_set1_epi64(1 << 28));
            return (extreme & ~zeros(x)) | close;
        } else {
            const auto d = _mm512_sub_epi64(u, _mm512_set1_epi64((1 << 28) - Guard));
            const auto tail = _mm512_and_si512(d, _mm512_set1_epi64((1 << 29) - 1));
            const auto close = _mm512_cmp_epu64_mask(tail, _mm512_set1_epi64(2 * Guard), _MM_CMPINT_LE);
            return (extreme & ~zeros(x)) | close;
        }
    }
    static unsigned outside(Packet x, Packet y) noexcept {
        const auto a = abs(x.real).v, b = abs(x.imag).v, c = abs(y.real).v, d = abs(y.imag).v;
        const auto lo = _mm512_min_pd(_mm512_min_pd(a, b), _mm512_min_pd(c, d));
        const auto hi = _mm512_max_pd(_mm512_max_pd(a, b), _mm512_max_pd(c, d));
        const auto small = _mm512_cmp_pd_mask(lo, _mm512_set1_pd(0x1p-200), _CMP_NGE_UQ);
        const auto large = _mm512_cmp_pd_mask(hi, _mm512_set1_pd(0x1p200), _CMP_NLE_UQ);
        return small | large;
    }
    template <bool Division> static unsigned mismatch(numeric::Split<D8> r, numeric::Split<D8> i) noexcept {
        const auto valid =
            _mm512_cmp_pd_mask(r.hi.v, r.lo.v, _CMP_EQ_OQ) & _mm512_cmp_pd_mask(i.hi.v, i.lo.v, _CMP_EQ_OQ);
        if constexpr (!Division)
            return valid ^ 255;
        else {
            const auto zero =
                _mm512_cmp_pd_mask(_mm512_min_pd(abs(r.hi).v, abs(i.hi).v), _mm512_setzero_pd(), _CMP_EQ_OQ);
            return (valid ^ 255) | zero;
        }
    }
};
} // namespace

template <backend::Op Kind, ComplexScalar T>
std::size_t precise512(VectorView<T> x, VectorView<T> y, std::span<T> out, std::size_t first,
                       std::size_t count) noexcept {
    return ComplexPrecision<Eight, Kind, T>::run(x, y, out, first, count);
}

template std::size_t precise512<backend::Op::multiply>(VectorView<Complex<float>>, VectorView<Complex<float>>,
                                                       std::span<Complex<float>>, std::size_t,
                                                       std::size_t) noexcept;
template std::size_t precise512<backend::Op::divide>(VectorView<Complex<float>>, VectorView<Complex<float>>,
                                                     std::span<Complex<float>>, std::size_t,
                                                     std::size_t) noexcept;
template std::size_t precise512<backend::Op::multiply>(VectorView<Complex<double>>,
                                                       VectorView<Complex<double>>,
                                                       std::span<Complex<double>>, std::size_t,
                                                       std::size_t) noexcept;
template std::size_t precise512<backend::Op::divide>(VectorView<Complex<double>>, VectorView<Complex<double>>,
                                                     std::span<Complex<double>>, std::size_t,
                                                     std::size_t) noexcept;
} // namespace radix::arithmetic::detail
