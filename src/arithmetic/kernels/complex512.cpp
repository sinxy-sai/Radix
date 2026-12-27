#include "complex_binary.hpp"
#include "core/backend/simd/real512.hpp"

#include <bit>
#include <limits>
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
    static bool finite(V x) noexcept {
        using S = backend::avx512::RealLanes<R>;
        return (S::template cmp<_CMP_NLE_UQ>(S::abs(x), S::splat(std::numeric_limits<R>::max()))) == 0;
    }
    static V product(V u, V v) noexcept {
        if constexpr (std::same_as<R, float>) {
            const auto p = _mm512_mul_ps(_mm512_moveldup_ps(u), v);
            const auto q = _mm512_mul_ps(_mm512_movehdup_ps(u), _mm512_permute_ps(v, 0xb1));
            const auto flip = _mm512_set1_epi64(0x80000000LL);
            return _mm512_add_ps(p, _mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(q), flip)));
        } else {
            const auto p = _mm512_mul_pd(_mm512_movedup_pd(u), v);
            const auto q = _mm512_mul_pd(_mm512_permute_pd(u, 255), _mm512_permute_pd(v, 85));
            const auto flip = _mm512_maskz_set1_epi64(0x55, INT64_MIN);
            return _mm512_add_pd(p, _mm512_castsi512_pd(_mm512_xor_si512(_mm512_castpd_si512(q), flip)));
        }
    }
};
} // namespace

template <backend::Op Kind, ComplexScalar T>
std::size_t binary512(VectorView<T> x, VectorView<T> y, std::span<T> out) noexcept {
    return ComplexBinary<Lanes<typename T::value_type>, Kind, T>::run(x, y, out);
}

#define RADIX_COMPLEX512(T)                                                                                  \
    template std::size_t binary512<Op::add>(VectorView<T>, VectorView<T>, std::span<T>) noexcept;            \
    template std::size_t binary512<Op::subtract>(VectorView<T>, VectorView<T>, std::span<T>) noexcept;       \
    template std::size_t binary512<Op::multiply>(VectorView<T>, VectorView<T>, std::span<T>) noexcept
RADIX_COMPLEX512(Complex<float>);
RADIX_COMPLEX512(Complex<double>);
#undef RADIX_COMPLEX512
} // namespace radix::arithmetic::detail
