#include "dispatch.hpp"
#include "avx2_math.hpp"
#include <radix/core/backend.hpp>

#include <immintrin.h>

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

template<Op Kernel, Real T>
std::size_t loop(VectorView<T> a, VectorView<T> b, std::span<T> out) noexcept {
    constexpr bool binary = Kernel == Op::add || Kernel == Op::subtract ||
                            Kernel == Op::multiply || Kernel == Op::divide;
    constexpr auto lanes = 32 / sizeof(T);
    const auto end = out.size() / lanes * lanes;
    for (std::size_t i = 0; i < end; i += lanes) {
        if constexpr (std::same_as<T, float>) {
            const auto x = a.size() == 1 ? _mm256_set1_ps(a[0]) : _mm256_loadu_ps(a.data() + i);
            __m256 result;
            if constexpr (binary) {
                const auto y = b.size() == 1 ? _mm256_set1_ps(b[0]) : _mm256_loadu_ps(b.data() + i);
                if constexpr (Kernel == Op::add) result = _mm256_add_ps(x, y);
                if constexpr (Kernel == Op::subtract) result = _mm256_sub_ps(x, y);
                if constexpr (Kernel == Op::multiply) result = _mm256_mul_ps(x, y);
                if constexpr (Kernel == Op::divide) result = _mm256_div_ps(x, y);
            } else if constexpr (Kernel == Op::abs) result = _mm256_andnot_ps(_mm256_set1_ps(-0.f), x);
            else if constexpr (Kernel == Op::sqrt) result = _mm256_sqrt_ps(x);
            else if constexpr (Kernel == Op::floor) result = _mm256_floor_ps(x);
            else if constexpr (Kernel == Op::ceil) result = _mm256_ceil_ps(x);
            else if constexpr (Kernel == Op::round) result = round_away(x);
            else result = _mm256_round_ps(x, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
            _mm256_storeu_ps(out.data() + i, result);
        } else {
            const auto x = a.size() == 1 ? _mm256_set1_pd(a[0]) : _mm256_loadu_pd(a.data() + i);
            __m256d result;
            if constexpr (binary) {
                const auto y = b.size() == 1 ? _mm256_set1_pd(b[0]) : _mm256_loadu_pd(b.data() + i);
                if constexpr (Kernel == Op::add) result = _mm256_add_pd(x, y);
                if constexpr (Kernel == Op::subtract) result = _mm256_sub_pd(x, y);
                if constexpr (Kernel == Op::multiply) result = _mm256_mul_pd(x, y);
                if constexpr (Kernel == Op::divide) result = _mm256_div_pd(x, y);
            } else if constexpr (Kernel == Op::abs) result = _mm256_andnot_pd(_mm256_set1_pd(-0.), x);
            else if constexpr (Kernel == Op::sqrt) result = _mm256_sqrt_pd(x);
            else if constexpr (Kernel == Op::floor) result = _mm256_floor_pd(x);
            else if constexpr (Kernel == Op::ceil) result = _mm256_ceil_pd(x);
            else if constexpr (Kernel == Op::round) result = round_away(x);
            else result = _mm256_round_pd(x, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
            _mm256_storeu_pd(out.data() + i, result);
        }
    }
    return end;
}

}  // namespace

template<Real T>
std::size_t prefix(Op op, VectorView<T> a, VectorView<T> b, std::span<T> out,
                   Unary<T> fallback, Binary<T> binary) noexcept {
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
        case Op::sqrt: return loop<Op::sqrt>(a, b, out);
        case Op::log: return math_prefix<Op::log, math::Portable>(a, b, out, fallback, binary);
        case Op::log2: return math_prefix<Op::log2, math::Portable>(a, b, out, fallback, binary);
        case Op::log10: return math_prefix<Op::log10, math::Portable>(a, b, out, fallback, binary);
        case Op::log1p: return math_prefix<Op::log1p, math::Portable>(a, b, out, fallback, binary);
        case Op::pow: return math_prefix<Op::pow, math::Portable>(a, b, out, fallback, binary);
        default:
#ifdef RADIX_HAS_FMA
            if (fma_enabled()) return fused_prefix(op, a, b, out, fallback, binary);
#endif
            return elementary_prefix<math::Portable>(op, a, b, out, fallback, binary);
    }
}

template std::size_t prefix(Op, VectorView<float>, VectorView<float>, std::span<float>,
                            Unary<float>, Binary<float>) noexcept;
template std::size_t prefix(Op, VectorView<double>, VectorView<double>, std::span<double>,
                            Unary<double>, Binary<double>) noexcept;

}  // namespace radix::backend::avx2
