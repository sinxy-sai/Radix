#include "dispatch.hpp"
#include "exp_coefficients.hpp"
#include "avx2_math.hpp"
#include <radix/core/constants.hpp>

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

// Use the scalar kernel's reduction, coefficient order and binary64 intermediates.
// Only normal double scale factors enter this path, so 2^k is an exponent field.
template<bool BaseTwo, bool MinusOne>
__m256d exponential(__m256d x) noexcept {
    using namespace exp_constants;
    const auto z = BaseTwo ? x : _mm256_mul_pd(x, _mm256_set1_pd(inv_ln2));
    const auto half = _mm256_or_pd(_mm256_and_pd(z, _mm256_set1_pd(-0.0)), _mm256_set1_pd(0.5));
    const auto k32 = _mm256_cvttpd_epi32(_mm256_add_pd(z, half));
    const auto k = _mm256_cvtepi32_pd(k32);
    __m256d r;
    if constexpr (BaseTwo) {
        r = _mm256_mul_pd(_mm256_sub_pd(x, k), _mm256_set1_pd(constants::ln2<double>));
    } else {
        r = _mm256_sub_pd(_mm256_sub_pd(x, _mm256_mul_pd(k, _mm256_set1_pd(ln2_head))),
                          _mm256_mul_pd(k, _mm256_set1_pd(ln2_tail)));
    }
    auto p = _mm256_set1_pd(reciprocal_factorials.back());
    for (int j = 15; j >= 2; --j)
        p = _mm256_add_pd(_mm256_set1_pd(reciprocal_factorials[j]), _mm256_mul_pd(r, p));
    const auto tail = _mm256_add_pd(r, _mm256_mul_pd(_mm256_mul_pd(r, r), p));
    const auto field = _mm256_add_epi64(_mm256_cvtepi32_epi64(k32), _mm256_set1_epi64x(1023));
    const auto scale = _mm256_castsi256_pd(_mm256_slli_epi64(field, 52));
    const auto one = _mm256_set1_pd(1);
    const auto value = _mm256_mul_pd(scale, _mm256_add_pd(one, tail));
    if constexpr (!MinusOne) return value;
    // Avoid cancellation for k = 0, +/-1 just as in the scalar kernel.
    auto v = _mm256_sub_pd(value, one);
    v = _mm256_blendv_pd(v, tail, _mm256_cmp_pd(k, _mm256_setzero_pd(), _CMP_EQ_OQ));
    v = _mm256_blendv_pd(v, _mm256_add_pd(one, _mm256_add_pd(tail, tail)),
                         _mm256_cmp_pd(k, one, _CMP_EQ_OQ));
    v = _mm256_blendv_pd(v, _mm256_mul_pd(_mm256_set1_pd(0.5), _mm256_sub_pd(tail, one)),
                         _mm256_cmp_pd(k, _mm256_set1_pd(-1), _CMP_EQ_OQ));
    return _mm256_blendv_pd(v, x, _mm256_cmp_pd(x, _mm256_setzero_pd(), _CMP_EQ_OQ));
}

template<bool BaseTwo, bool MinusOne = false, Real T>
std::size_t exp_prefix(VectorView<T> a, std::span<T> out, Unary<T> fallback) noexcept {
    constexpr bool single = std::same_as<T, float>;
    const auto limit = _mm256_set1_pd(BaseTwo ? 1022 : 700);
    const auto end = out.size() / 4 * 4;
    for (std::size_t i = 0; i < end; i += 4) {
        __m256d x;
        if constexpr (single) x = _mm256_cvtps_pd(_mm_loadu_ps(a.data() + i));
        else x = _mm256_loadu_pd(a.data() + i);
        const auto magnitude = _mm256_andnot_pd(_mm256_set1_pd(-0.0), x);
        if (_mm256_movemask_pd(_mm256_cmp_pd(magnitude, limit, _CMP_LE_OQ)) != 15) {
            // NaNs, infinities, overflow and gradual underflow retain scalar semantics.
            for (std::size_t j = i; j < i + 4; ++j) out[j] = fallback(a[j]);
            continue;
        }
        const auto v = exponential<BaseTwo, MinusOne>(x);
        if constexpr (single) _mm_storeu_ps(out.data() + i, _mm256_cvtpd_ps(v));
        else _mm256_storeu_pd(out.data() + i, v);
    }
    return end;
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
        case Op::exp: return exp_prefix<false>(a, out, fallback);
        case Op::expm1: return exp_prefix<false, true>(a, out, fallback);
        case Op::exp2: return exp_prefix<true>(a, out, fallback);
        case Op::log: return math_prefix<Op::log>(a, b, out, fallback, binary);
        case Op::log2: return math_prefix<Op::log2>(a, b, out, fallback, binary);
        case Op::log10: return math_prefix<Op::log10>(a, b, out, fallback, binary);
        case Op::log1p: return math_prefix<Op::log1p>(a, b, out, fallback, binary);
        case Op::pow: return math_prefix<Op::pow>(a, b, out, fallback, binary);
        case Op::sin: return math_prefix<Op::sin>(a, b, out, fallback, binary);
        case Op::cos: return math_prefix<Op::cos>(a, b, out, fallback, binary);
        case Op::tan: return math_prefix<Op::tan>(a, b, out, fallback, binary);
        case Op::asin: return math_prefix<Op::asin>(a, b, out, fallback, binary);
        case Op::acos: return math_prefix<Op::acos>(a, b, out, fallback, binary);
        case Op::atan: return math_prefix<Op::atan>(a, b, out, fallback, binary);
        case Op::atan2: return math_prefix<Op::atan2>(a, b, out, fallback, binary);
        case Op::none: return 0;
    }
    return 0;
}

template std::size_t prefix(Op, VectorView<float>, VectorView<float>, std::span<float>,
                            Unary<float>, Binary<float>) noexcept;
template std::size_t prefix(Op, VectorView<double>, VectorView<double>, std::span<double>,
                            Unary<double>, Binary<double>) noexcept;

}  // namespace radix::backend::avx2
