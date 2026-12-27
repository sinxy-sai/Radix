#include "elementary/kernels/dispatch.hpp"
#include "hyperbolic.hpp"
#include "avx512.hpp"
#include "core/backend/compensated.hpp"
#include <bit>
#include <immintrin.h>

namespace radix::backend::avx512 {
namespace {

using V = __m512d;

RADIX_KERNEL_INLINE V c(double x) noexcept {
    return _mm512_set1_pd(x);
}
RADIX_KERNEL_INLINE V product(V x, V y) noexcept {
    return _mm512_mul_pd(x, y);
}

template <Op Kernel>
std::size_t hyperbolic(VectorView<float> input, std::span<float> out, Unary<float> fallback) noexcept {
    const auto end = input.size() / 8 * 8;
    for (std::size_t i = 0; i < end; i += 8) {
        const auto x = _mm512_cvtps_pd(_mm256_loadu_ps(input.data() + i));
        const auto a = _mm512_abs_pd(x);
        const auto small = _mm512_cmp_pd_mask(a, c(2.), _CMP_LE_OQ);
        const auto valid = _mm512_cmp_pd_mask(a, c(90.), _CMP_LE_OQ);
        V value = _mm512_setzero_pd();
        if (small) value = math::float_hyperbolic<Kernel, D8>(D8{_mm512_maskz_mov_pd(small, x)}).value;
        if (small != 255) {
            // For |x| > 2 the exponential subtraction is well conditioned.
            const auto e =
                math::float_exponential<Op::exp, Float8>(D8{_mm512_maskz_mov_pd(valid, a)}, Float8::factor)
                    .value;
            const auto inv = _mm512_div_pd(c(1.), e);
            V large;
            if constexpr (Kernel == Op::tanh)
                large = _mm512_div_pd(_mm512_sub_pd(e, inv), _mm512_add_pd(e, inv));
            else
                large = product(c(.5), Kernel == Op::sinh ? _mm512_sub_pd(e, inv) : _mm512_add_pd(e, inv));
            if constexpr (Kernel != Op::cosh) large = Float8::with_sign(large, x).value;
            value = _mm512_mask_mov_pd(large, small, value);
        }
        auto retry = Float8::store(value, math::float_hyperbolic_guard, valid, out.data() + i);
        while (retry) {
            const auto j = i + std::countr_zero(retry);
            out[j] = fallback(input[j]);
            retry &= retry - 1;
        }
    }
    return end;
}

} // namespace

std::size_t sincos_prefix(VectorView<float> x, std::span<float> s, std::span<float> c_out,
                          Unary<float> sin_fn, Unary<float> cos_fn) noexcept {
    return math::float_sincos<Float8>(x, s, c_out, sin_fn, cos_fn);
}

std::size_t float_prefix(Op op, VectorView<float> input, VectorView<float> other, std::span<float> out,
                         Unary<float> fallback, Binary<float> binary) noexcept {
    switch (op) {
        case Op::asin:
            return math::float_batch<Op::asin, Float8>(input, other, out, fallback, binary);
        case Op::acos:
            return math::float_batch<Op::acos, Float8>(input, other, out, fallback, binary);
        case Op::atan:
            return math::float_batch<Op::atan, Float8>(input, other, out, fallback, binary);
        case Op::atan2:
            return math::float_batch<Op::atan2, Float8>(input, other, out, fallback, binary);
        case Op::exp:
            return math::float_batch<Op::exp, Float8>(input, other, out, fallback, binary);
        case Op::exp2:
            return math::float_batch<Op::exp2, Float8>(input, other, out, fallback, binary);
        case Op::expm1:
            return math::float_batch<Op::expm1, Float8>(input, other, out, fallback, binary);
        case Op::log:
            return math::float_batch<Op::log, Float8>(input, other, out, fallback, binary);
        case Op::log1p:
            return math::float_batch<Op::log1p, Float8>(input, other, out, fallback, binary);
        case Op::log2:
            return math::float_batch<Op::log2, Float8>(input, other, out, fallback, binary);
        case Op::log10:
            return math::float_batch<Op::log10, Float8>(input, other, out, fallback, binary);
        case Op::pow:
            return math::float_batch<Op::pow, Float8>(input, other, out, fallback, binary);
        case Op::sinh:
            return hyperbolic<Op::sinh>(input, out, fallback);
        case Op::cosh:
            return hyperbolic<Op::cosh>(input, out, fallback);
        case Op::tanh:
            return hyperbolic<Op::tanh>(input, out, fallback);
        case Op::sin:
            return math::float_batch<Op::sin, Float8>(input, other, out, fallback, binary);
        case Op::cos:
            return math::float_batch<Op::cos, Float8>(input, other, out, fallback, binary);
        case Op::tan:
            return math::float_batch<Op::tan, Float8>(input, other, out, fallback, binary);
        case Op::sinpi:
            return math::float_batch<Op::sinpi, Float8>(input, other, out, fallback, binary);
        case Op::cospi:
            return math::float_batch<Op::cospi, Float8>(input, other, out, fallback, binary);
        default:
            return 0;
    }
}

} // namespace radix::backend::avx512
