#include "dispatch.hpp"

#include <immintrin.h>

namespace radix::arithmetic::detail {

template<Direction Kernel, Real T>
T native_integral(T x) noexcept {
    constexpr int mode = _MM_FROUND_NO_EXC |
        (Kernel == Direction::floor ? _MM_FROUND_TO_NEG_INF :
         Kernel == Direction::ceil ? _MM_FROUND_TO_POS_INF : _MM_FROUND_TO_ZERO);
    if constexpr (Kernel == Direction::round) {
        // The predecessor of 1/2 is small enough that the largest input
        // below a tie stays below the next integer. At an exact tie the
        // sum rounds to the integer, including 1/2 + prev(1/2) -> 1.
        constexpr T bias = std::same_as<T, float> ? T(0x1.fffffep-2f) : T(0x1.fffffffffffffp-2);
        x += backend::avx2::signed_magnitude(bias, x);
    }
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
template double native_integral<Direction::round>(double) noexcept;

}  // namespace radix::arithmetic::detail

namespace radix::backend::avx2 {
namespace {

__m256 round_away(__m256 x) noexcept {
    const auto sign = _mm256_set1_ps(-0.0f);
    const auto t = _mm256_round_ps(x, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
    const auto d = _mm256_andnot_ps(sign, _mm256_sub_ps(x, t));
    const auto step = _mm256_or_ps(_mm256_and_ps(x, sign), _mm256_set1_ps(1));
    return _mm256_blendv_ps(t, _mm256_add_ps(t, step),
                            _mm256_cmp_ps(d, _mm256_set1_ps(0.5f), _CMP_GE_OQ));
}

__m256d round_away(__m256d x) noexcept {
    const auto sign = _mm256_set1_pd(-0.0);
    const auto t = _mm256_round_pd(x, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
    const auto d = _mm256_andnot_pd(sign, _mm256_sub_pd(x, t));
    const auto step = _mm256_or_pd(_mm256_and_pd(x, sign), _mm256_set1_pd(1));
    return _mm256_blendv_pd(t, _mm256_add_pd(t, step),
                            _mm256_cmp_pd(d, _mm256_set1_pd(0.5), _CMP_GE_OQ));
}

template<Op Kernel, bool BroadcastA, bool BroadcastB, Real T>
std::size_t blocks(VectorView<T> a, VectorView<T> b, std::span<T> out) noexcept {
    constexpr bool binary = Kernel == Op::add || Kernel == Op::subtract ||
                            Kernel == Op::multiply || Kernel == Op::divide;
    constexpr auto lanes = 32 / sizeof(T);
    const auto end = out.size() / lanes * lanes;
    const auto group = [&](std::size_t i) {
        if constexpr (std::same_as<T, float>) {
            const auto x = BroadcastA ? _mm256_set1_ps(a[0]) : _mm256_loadu_ps(a.data() + i);
            __m256 result;
            if constexpr (binary) {
                const auto y = BroadcastB ? _mm256_set1_ps(b[0]) : _mm256_loadu_ps(b.data() + i);
                if constexpr (Kernel == Op::add) result = _mm256_add_ps(x, y);
                if constexpr (Kernel == Op::subtract) result = _mm256_sub_ps(x, y);
                if constexpr (Kernel == Op::multiply) result = _mm256_mul_ps(x, y);
                if constexpr (Kernel == Op::divide) result = _mm256_div_ps(x, y);
            } else if constexpr (Kernel == Op::abs) result = _mm256_andnot_ps(_mm256_set1_ps(-0.f), x);
            else if constexpr (Kernel == Op::floor) result = _mm256_floor_ps(x);
            else if constexpr (Kernel == Op::ceil) result = _mm256_ceil_ps(x);
            else if constexpr (Kernel == Op::round) result = round_away(x);
            else result = _mm256_round_ps(x, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
            _mm256_storeu_ps(out.data() + i, result);
        } else {
            const auto x = BroadcastA ? _mm256_set1_pd(a[0]) : _mm256_loadu_pd(a.data() + i);
            __m256d result;
            if constexpr (binary) {
                const auto y = BroadcastB ? _mm256_set1_pd(b[0]) : _mm256_loadu_pd(b.data() + i);
                if constexpr (Kernel == Op::add) result = _mm256_add_pd(x, y);
                if constexpr (Kernel == Op::subtract) result = _mm256_sub_pd(x, y);
                if constexpr (Kernel == Op::multiply) result = _mm256_mul_pd(x, y);
                if constexpr (Kernel == Op::divide) result = _mm256_div_pd(x, y);
            } else if constexpr (Kernel == Op::abs) result = _mm256_andnot_pd(_mm256_set1_pd(-0.), x);
            else if constexpr (Kernel == Op::floor) result = _mm256_floor_pd(x);
            else if constexpr (Kernel == Op::ceil) result = _mm256_ceil_pd(x);
            else if constexpr (Kernel == Op::round) result = round_away(x);
            else result = _mm256_round_pd(x, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
            _mm256_storeu_pd(out.data() + i, result);
        }
    };
    std::size_t i = 0;
    for (; end - i >= 4 * lanes; i += 4 * lanes) {
        group(i);
        group(i + lanes);
        group(i + 2 * lanes);
        group(i + 3 * lanes);
    }
    for (; i < end; i += lanes) group(i);
    return end;
}

template<Op Kernel, Real T>
std::size_t loop(VectorView<T> a, VectorView<T> b, std::span<T> out) noexcept {
    // A complete SIMD group can have at most one singleton operand.
    if constexpr (Kernel == Op::add || Kernel == Op::subtract ||
                  Kernel == Op::multiply || Kernel == Op::divide) {
        if (a.size() == 1) return blocks<Kernel, true, false>(a, b, out);
        if (b.size() == 1) return blocks<Kernel, false, true>(a, b, out);
    }
    return blocks<Kernel, false, false>(a, b, out);
}

}  // namespace

template<Real T>
std::size_t arithmetic_prefix(Op op, VectorView<T> a, VectorView<T> b, std::span<T> out) noexcept {
    switch (op) {
        case Op::abs: return loop<Op::abs>(a, b, out);
        case Op::trunc: return loop<Op::trunc>(a, b, out);
        case Op::floor: return loop<Op::floor>(a, b, out);
        case Op::ceil: return loop<Op::ceil>(a, b, out);
        case Op::round: return loop<Op::round>(a, b, out);
        case Op::add: return loop<Op::add>(a, b, out);
        case Op::subtract: return loop<Op::subtract>(a, b, out);
        case Op::multiply: return loop<Op::multiply>(a, b, out);
        case Op::divide: return loop<Op::divide>(a, b, out);
        default: return 0;
    }
}

template std::size_t arithmetic_prefix(Op, VectorView<float>, VectorView<float>, std::span<float>) noexcept;
template std::size_t arithmetic_prefix(Op, VectorView<double>, VectorView<double>, std::span<double>) noexcept;

template<Real T>
std::size_t multiply_add_prefix(VectorView<T> x, VectorView<T> y, VectorView<T> z, std::span<T> out) noexcept {
    constexpr unsigned lanes = 32 / sizeof(T);
    const auto end = out.size() / lanes * lanes;
    for (std::size_t i = 0; i < end; i += lanes) {
        if constexpr (std::same_as<T, float>) {
            const auto load = [i](VectorView<T> a) {
                return a.size() == 1 ? _mm256_set1_ps(a[0]) : _mm256_loadu_ps(a.data() + i);
            };
            const auto product = _mm256_mul_ps(load(x), load(y));
            _mm256_storeu_ps(out.data() + i, _mm256_add_ps(product, load(z)));
        } else {
            const auto load = [i](VectorView<T> a) {
                return a.size() == 1 ? _mm256_set1_pd(a[0]) : _mm256_loadu_pd(a.data() + i);
            };
            const auto product = _mm256_mul_pd(load(x), load(y));
            _mm256_storeu_pd(out.data() + i, _mm256_add_pd(product, load(z)));
        }
    }
    return end;
}

template std::size_t multiply_add_prefix(VectorView<float>, VectorView<float>, VectorView<float>,
                                         std::span<float>) noexcept;
template std::size_t multiply_add_prefix(VectorView<double>, VectorView<double>, VectorView<double>,
                                         std::span<double>) noexcept;

}  // namespace radix::backend::avx2
