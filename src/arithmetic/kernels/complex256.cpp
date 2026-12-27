#include "complex_binary.hpp"
#include "core/backend/simd/real256.hpp"

#include <bit>
#include <limits>
#include <cstdint>

namespace radix::arithmetic::detail {

template <ComplexScalar T> std::size_t conjugate256(const T* x, T* out, std::size_t n) noexcept {
    const auto sign = std::same_as<T, Complex<float>>
                          ? _mm256_castps_pd(_mm256_set_ps(-0.f, 0.f, -0.f, 0.f, -0.f, 0.f, -0.f, 0.f))
                          : _mm256_set_pd(-0., 0., -0., 0.);
    constexpr auto width = 32 / sizeof(T);
    std::size_t i = 0;
    for (; i + width <= n; i += width) {
        const auto z = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i),
                            _mm256_xor_si256(z, _mm256_castpd_si256(sign)));
    }
    return i;
}

namespace {
using backend::Op;
template <Real R> struct Lanes : backend::avx2::RealLanes<R> {
    using V = typename backend::avx2::RealLanes<R>::V;
    static V repeat(Complex<R> z) noexcept {
        if constexpr (std::same_as<R, float>)
            return _mm256_castsi256_ps(_mm256_set1_epi64x(std::bit_cast<std::int64_t>(z)));
        else
            return _mm256_setr_pd(z.real(), z.imag(), z.real(), z.imag());
    }
    static bool finite(V x) noexcept {
        using S = backend::avx2::RealLanes<R>;
        return S::mask(S::template cmp<_CMP_NLE_UQ>(S::abs(x), S::splat(std::numeric_limits<R>::max()))) == 0;
    }
    static V product(V u, V v) noexcept {
        if constexpr (std::same_as<R, float>) {
            const auto p = _mm256_mul_ps(_mm256_moveldup_ps(u), v);
            const auto q = _mm256_mul_ps(_mm256_movehdup_ps(u), _mm256_permute_ps(v, 0xb1));
            return _mm256_addsub_ps(p, q);
        } else {
            const auto p = _mm256_mul_pd(_mm256_movedup_pd(u), v);
            const auto q = _mm256_mul_pd(_mm256_permute_pd(u, 15), _mm256_permute_pd(v, 5));
            return _mm256_addsub_pd(p, q);
        }
    }
};
} // namespace

template <backend::Op Kind, ComplexScalar T>
std::size_t binary256(VectorView<T> x, VectorView<T> y, std::span<T> out) noexcept {
    return ComplexBinary<Lanes<typename T::value_type>, Kind, T>::run(x, y, out);
}

template <ComplexScalar T>
std::size_t extract256(const T* x, typename T::value_type* out, std::size_t n, bool imaginary) noexcept {
    using R = typename T::value_type;
    const auto* src = reinterpret_cast<const R*>(x);
    constexpr auto width = 32 / sizeof(R);
    std::size_t i = 0;
    for (; i + width <= n; i += width) {
        if constexpr (std::same_as<R, float>) {
            const auto a = _mm256_loadu_ps(src + 2 * i), b = _mm256_loadu_ps(src + 2 * i + 8);
            const auto v = imaginary ? _mm256_shuffle_ps(a, b, 0xdd) : _mm256_shuffle_ps(a, b, 0x88);
            _mm256_storeu_ps(out + i, _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(v), 0xd8)));
        } else {
            const auto a = _mm256_loadu_pd(src + 2 * i), b = _mm256_loadu_pd(src + 2 * i + 4);
            const auto v = imaginary ? _mm256_unpackhi_pd(a, b) : _mm256_unpacklo_pd(a, b);
            _mm256_storeu_pd(out + i, _mm256_permute4x64_pd(v, 0xd8));
        }
    }
    return i;
}

#define RADIX_COMPLEX256(T)                                                                                  \
    template std::size_t conjugate256(const T*, T*, std::size_t) noexcept;                                   \
    template std::size_t binary256<Op::add>(VectorView<T>, VectorView<T>, std::span<T>) noexcept;            \
    template std::size_t binary256<Op::subtract>(VectorView<T>, VectorView<T>, std::span<T>) noexcept;       \
    template std::size_t binary256<Op::multiply>(VectorView<T>, VectorView<T>, std::span<T>) noexcept;       \
    template std::size_t extract256(const T*, T::value_type*, std::size_t, bool) noexcept
RADIX_COMPLEX256(Complex<float>);
RADIX_COMPLEX256(Complex<double>);
#undef RADIX_COMPLEX256
} // namespace radix::arithmetic::detail
