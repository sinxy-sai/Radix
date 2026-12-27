#include "dispatch.hpp"
#include "core/backend/simd/real256.hpp"
#include "basic.hpp"
#include "ternary.hpp"

#include <immintrin.h>

namespace radix::arithmetic::detail {

template <Direction Kernel, Real T> T native_integral(T x) noexcept {
    constexpr int mode = _MM_FROUND_NO_EXC | (Kernel == Direction::floor     ? _MM_FROUND_TO_NEG_INF
                                              : Kernel == Direction::ceil    ? _MM_FROUND_TO_POS_INF
                                              : Kernel == Direction::nearest ? _MM_FROUND_TO_NEAREST_INT
                                                                             : _MM_FROUND_TO_ZERO);
    if constexpr (Kernel == Direction::round) x += round_bias(x);
    if constexpr (std::same_as<T, float>)
        return _mm_cvtss_f32(_mm_round_ss(_mm_setzero_ps(), _mm_set_ss(x), mode));
    else
        return _mm_cvtsd_f64(_mm_round_sd(_mm_setzero_pd(), _mm_set_sd(x), mode));
}

template float native_integral<Direction::trunc>(float) noexcept;
template double native_integral<Direction::trunc>(double) noexcept;
template float native_integral<Direction::floor>(float) noexcept;
template double native_integral<Direction::floor>(double) noexcept;
template float native_integral<Direction::ceil>(float) noexcept;
template double native_integral<Direction::ceil>(double) noexcept;
template float native_integral<Direction::round>(float) noexcept;
template float native_integral<Direction::nearest>(float) noexcept;
template double native_integral<Direction::round>(double) noexcept;
template double native_integral<Direction::nearest>(double) noexcept;

} // namespace radix::arithmetic::detail

namespace radix::backend::avx2 {

template <Real T>
std::size_t arithmetic_prefix(Op op, VectorView<T> a, VectorView<T> b, std::span<T> out) noexcept {
    return simd::Basic<RealLanes<T>, T>::prefix(op, a, b, out);
}

template std::size_t arithmetic_prefix(Op, VectorView<float>, VectorView<float>, std::span<float>) noexcept;
template std::size_t arithmetic_prefix(Op, VectorView<double>, VectorView<double>,
                                       std::span<double>) noexcept;

template <Real T>
std::size_t clip_prefix(VectorView<T> x, VectorView<T> lo, VectorView<T> hi, std::span<T> out) noexcept {
    return simd::ternary_prefix<RealLanes<T>>(
        x, lo, hi, out, [](auto a, auto b, auto c) { return simd::Basic<RealLanes<T>, T>::clip(a, b, c); });
}

template std::size_t clip_prefix(VectorView<float>, VectorView<float>, VectorView<float>,
                                 std::span<float>) noexcept;
template std::size_t clip_prefix(VectorView<double>, VectorView<double>, VectorView<double>,
                                 std::span<double>) noexcept;

template <Real T>
std::size_t multiply_add_prefix(VectorView<T> x, VectorView<T> y, VectorView<T> z,
                                std::span<T> out) noexcept {
    using L = RealLanes<T>;
    return simd::ternary_prefix<RealLanes<T>>(x, y, z, out,
                                              [](auto a, auto b, auto c) { return L::add(L::mul(a, b), c); });
}

template std::size_t multiply_add_prefix(VectorView<float>, VectorView<float>, VectorView<float>,
                                         std::span<float>) noexcept;
template std::size_t multiply_add_prefix(VectorView<double>, VectorView<double>, VectorView<double>,
                                         std::span<double>) noexcept;

} // namespace radix::backend::avx2
