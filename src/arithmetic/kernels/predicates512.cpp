#include "arithmetic/predicates.hpp"
#include "core/backend/simd/stream.hpp"

#include <immintrin.h>
#include <limits>

namespace radix::arithmetic::detail {
namespace {
using backend::Op;

// Use AVX-512F throughout. A mask-to-byte instruction would require
// AVX-512BW, which is not implied by the dispatcher's feature test.
template <Op K, int Test, Real T>
std::size_t compare(VectorView<T> x, VectorView<T> y, MaskOutput out) noexcept {
    constexpr bool single = std::same_as<T, float>;
    constexpr std::size_t lanes = 64 / sizeof(T);
    const auto end = out.size() / lanes * lanes;
    for (std::size_t i = 0; i < end; i += lanes) {
        __mmask16 mask;
        if constexpr (single) {
            const auto a = _mm512_loadu_ps(x.data() + i);
            if constexpr (K == Op::signbit)
                mask = _mm512_cmp_epi32_mask(_mm512_castps_si512(a), _mm512_setzero_si512(), _MM_CMPINT_LT);
            else if constexpr (K == Op::isnan)
                mask = _mm512_cmp_ps_mask(a, a, _CMP_UNORD_Q);
            else if constexpr (K == Op::isfinite || K == Op::isinf)
                mask = _mm512_cmp_ps_mask(_mm512_abs_ps(a),
                                          _mm512_set1_ps(std::numeric_limits<T>::infinity()), Test);
            else
                mask = _mm512_cmp_ps_mask(a, _mm512_loadu_ps(y.data() + i), Test);
        } else {
            const auto a = _mm512_loadu_pd(x.data() + i);
            if constexpr (K == Op::signbit)
                mask = _mm512_cmp_epi64_mask(_mm512_castpd_si512(a), _mm512_setzero_si512(), _MM_CMPINT_LT);
            else if constexpr (K == Op::isnan)
                mask = _mm512_cmp_pd_mask(a, a, _CMP_UNORD_Q);
            else if constexpr (K == Op::isfinite || K == Op::isinf) {
                const auto bits = _mm512_and_si512(_mm512_castpd_si512(a), _mm512_set1_epi64(INT64_MAX));
                mask = _mm512_cmp_pd_mask(_mm512_castsi512_pd(bits),
                                          _mm512_set1_pd(std::numeric_limits<T>::infinity()), Test);
            } else
                mask = _mm512_cmp_pd_mask(a, _mm512_loadu_pd(y.data() + i), Test);
        }
        const auto values = _mm512_maskz_set1_epi32(mask, 1);
        const auto bytes = _mm512_maskz_cvtepi32_epi8(0xffff, values);
        auto* dst = reinterpret_cast<__m128i*>(out.data() + i);
        if constexpr (single)
            _mm_storeu_si128(dst, bytes);
        else
            _mm_storel_epi64(dst, bytes);
    }
    return end;
}
} // namespace

template <Real T> std::size_t compare512(Op op, VectorView<T> x, VectorView<T> y, MaskOutput out) noexcept {
    switch (op) {
        case Op::isfinite:
            return compare<Op::isfinite, _CMP_LT_OQ>(x, y, out);
        case Op::isinf:
            return compare<Op::isinf, _CMP_EQ_OQ>(x, y, out);
        case Op::isnan:
            return compare<Op::isnan, _CMP_UNORD_Q>(x, y, out);
        case Op::signbit:
            return compare<Op::signbit, 0>(x, y, out);
        case Op::equal:
            return compare<Op::equal, _CMP_EQ_OQ>(x, y, out);
        case Op::not_equal:
            return compare<Op::not_equal, _CMP_NEQ_UQ>(x, y, out);
        case Op::less:
            return compare<Op::less, _CMP_LT_OQ>(x, y, out);
        case Op::less_equal:
            return compare<Op::less_equal, _CMP_LE_OQ>(x, y, out);
        case Op::greater:
            return compare<Op::greater, _CMP_GT_OQ>(x, y, out);
        case Op::greater_equal:
            return compare<Op::greater_equal, _CMP_GE_OQ>(x, y, out);
        default:
            return 0;
    }
}

template <Real T>
std::size_t select512(MaskInput mask, VectorView<T> x, VectorView<T> y, std::span<T> out) noexcept {
    constexpr std::size_t lanes = 64 / sizeof(T);
    const auto end = out.size() / lanes * lanes;
    backend::simd::stream_groups<lanes>(end, out, x, y, [&](std::size_t i) {
        const auto* src = reinterpret_cast<const __m128i*>(mask.data() + i);
        if constexpr (std::same_as<T, float>) {
            const auto test = _mm512_maskz_cvtepu8_epi32(0xffff, _mm_loadu_si128(src));
            const auto take = _mm512_test_epi32_mask(test, test);
            const auto a = _mm512_loadu_ps(x.data() + i), b = _mm512_loadu_ps(y.data() + i);
            _mm512_storeu_ps(out.data() + i, _mm512_mask_blend_ps(take, b, a));
        } else {
            const auto test = _mm512_maskz_cvtepu8_epi64(0xff, _mm_loadl_epi64(src));
            const auto take = _mm512_test_epi64_mask(test, test);
            const auto a = _mm512_loadu_pd(x.data() + i), b = _mm512_loadu_pd(y.data() + i);
            _mm512_storeu_pd(out.data() + i, _mm512_mask_blend_pd(take, b, a));
        }
    });
    return end;
}

template std::size_t compare512(Op, VectorView<float>, VectorView<float>, MaskOutput) noexcept;
template std::size_t compare512(Op, VectorView<double>, VectorView<double>, MaskOutput) noexcept;
template std::size_t select512(MaskInput, VectorView<float>, VectorView<float>, std::span<float>) noexcept;
template std::size_t select512(MaskInput, VectorView<double>, VectorView<double>, std::span<double>) noexcept;

} // namespace radix::arithmetic::detail
