#include "dispatch.hpp"

#include <immintrin.h>

namespace radix::backend::avx512 {
namespace {

// Keep singleton broadcasting in the AVX2 implementation. These loops
// have equal lengths, and the scalar tail handles an incomplete register.
template<Op Kernel, Real T>
std::size_t blocks(VectorView<T> a, VectorView<T> b, std::span<T> out) noexcept {
    constexpr auto lanes = 64 / sizeof(T);
    const auto end = out.size() / lanes * lanes;
    constexpr auto mode = (Kernel == Op::ceil ? _MM_FROUND_TO_POS_INF :
                           Kernel == Op::floor ? _MM_FROUND_TO_NEG_INF : _MM_FROUND_TO_ZERO)
                          | _MM_FROUND_NO_EXC;
    const auto group = [&](std::size_t i) {
        if constexpr (std::same_as<T, float>) {
            const auto x = _mm512_loadu_ps(a.data() + i);
            __m512 r;
            if constexpr (Kernel == Op::add) r = _mm512_add_ps(x, _mm512_loadu_ps(b.data() + i));
            else if constexpr (Kernel == Op::subtract) r = _mm512_sub_ps(x, _mm512_loadu_ps(b.data() + i));
            else if constexpr (Kernel == Op::multiply) r = _mm512_mul_ps(x, _mm512_loadu_ps(b.data() + i));
            else if constexpr (Kernel == Op::divide) r = _mm512_div_ps(x, _mm512_loadu_ps(b.data() + i));
            else if constexpr (Kernel == Op::abs) r = _mm512_abs_ps(x);
            else {
                r = _mm512_roundscale_ps(x, mode);
                if constexpr (Kernel == Op::round) {
                    const auto d = _mm512_abs_ps(_mm512_sub_ps(x, r));
                    const auto sign = _mm512_and_si512(_mm512_castps_si512(x), _mm512_set1_epi32(INT32_MIN));
                    const auto step = _mm512_or_si512(sign, _mm512_castps_si512(_mm512_set1_ps(1)));
                    r = _mm512_mask_add_ps(r, _mm512_cmp_ps_mask(d, _mm512_set1_ps(.5f), _CMP_GE_OQ),
                                           r, _mm512_castsi512_ps(step));
                }
            }
            _mm512_storeu_ps(out.data() + i, r);
        } else {
            const auto x = _mm512_loadu_pd(a.data() + i);
            __m512d r;
            if constexpr (Kernel == Op::add) r = _mm512_add_pd(x, _mm512_loadu_pd(b.data() + i));
            else if constexpr (Kernel == Op::subtract) r = _mm512_sub_pd(x, _mm512_loadu_pd(b.data() + i));
            else if constexpr (Kernel == Op::multiply) r = _mm512_mul_pd(x, _mm512_loadu_pd(b.data() + i));
            else if constexpr (Kernel == Op::divide) r = _mm512_div_pd(x, _mm512_loadu_pd(b.data() + i));
            else if constexpr (Kernel == Op::abs) r = _mm512_abs_pd(x);
            else {
                r = _mm512_roundscale_pd(x, mode);
                if constexpr (Kernel == Op::round) {
                    const auto d = _mm512_abs_pd(_mm512_sub_pd(x, r));
                    const auto sign = _mm512_and_si512(_mm512_castpd_si512(x), _mm512_set1_epi64(INT64_MIN));
                    const auto step = _mm512_or_si512(sign, _mm512_castpd_si512(_mm512_set1_pd(1)));
                    r = _mm512_mask_add_pd(r, _mm512_cmp_pd_mask(d, _mm512_set1_pd(.5), _CMP_GE_OQ),
                                           r, _mm512_castsi512_pd(step));
                }
            }
            _mm512_storeu_pd(out.data() + i, r);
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

}  // namespace

template<Real T>
std::size_t arithmetic_prefix(Op op, VectorView<T> a, VectorView<T> b, std::span<T> out) noexcept {
    switch (op) {
        case Op::abs: return blocks<Op::abs>(a, b, out);
        case Op::trunc: return blocks<Op::trunc>(a, b, out);
        case Op::floor: return blocks<Op::floor>(a, b, out);
        case Op::ceil: return blocks<Op::ceil>(a, b, out);
        case Op::round: return blocks<Op::round>(a, b, out);
        case Op::add: return blocks<Op::add>(a, b, out);
        case Op::subtract: return blocks<Op::subtract>(a, b, out);
        case Op::multiply: return blocks<Op::multiply>(a, b, out);
        case Op::divide: return blocks<Op::divide>(a, b, out);
        default: return 0;
    }
}

template std::size_t arithmetic_prefix(Op, VectorView<float>, VectorView<float>, std::span<float>) noexcept;
template std::size_t arithmetic_prefix(Op, VectorView<double>, VectorView<double>, std::span<double>) noexcept;

}  // namespace radix::backend::avx512
