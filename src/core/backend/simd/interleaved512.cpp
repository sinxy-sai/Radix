#include "core/backend/strided.hpp"

#include <immintrin.h>

namespace radix::backend::avx512 {
namespace {

// Two interleaved streams share a page but need not share an owner.
// Mask inactive addresses even on reads. The final element may sit
// immediately before an unmapped page, and neighbors can be written
// concurrently. Mask arithmetic too, to avoid spurious 0/0 exceptions.
template <Op K, Real T> void apply(std::size_t n, T* dst, const T* x, const T* y) noexcept {
    constexpr auto group = 32 / sizeof(T);
    for (std::size_t i = 0; i < n; i += group) {
        const auto left = n - i;
        constexpr unsigned full = sizeof(T) == 4 ? 0x5555u : 0x55u;
        const unsigned active = left >= group ? full : full & ((1u << (2 * left)) - 1u);
        if constexpr (std::same_as<T, float>) {
            const auto mask = static_cast<__mmask16>(active);
            const auto a = _mm512_maskz_loadu_ps(mask, x + 2 * i);
            __m512 value;
            if constexpr (K == Op::sqrt)
                value = _mm512_sqrt_ps(a);
            else {
                const auto b = _mm512_maskz_loadu_ps(mask, y + 2 * i);
                if constexpr (K == Op::add) value = _mm512_add_ps(a, b);
                if constexpr (K == Op::subtract) value = _mm512_sub_ps(a, b);
                if constexpr (K == Op::multiply) value = _mm512_mul_ps(a, b);
                if constexpr (K == Op::divide) value = _mm512_maskz_div_ps(mask, a, b);
            }
            _mm512_mask_storeu_ps(dst + 2 * i, mask, value);
        } else {
            const auto mask = static_cast<__mmask8>(active);
            const auto a = _mm512_maskz_loadu_pd(mask, x + 2 * i);
            __m512d value;
            if constexpr (K == Op::sqrt)
                value = _mm512_sqrt_pd(a);
            else {
                const auto b = _mm512_maskz_loadu_pd(mask, y + 2 * i);
                if constexpr (K == Op::add) value = _mm512_add_pd(a, b);
                if constexpr (K == Op::subtract) value = _mm512_sub_pd(a, b);
                if constexpr (K == Op::multiply) value = _mm512_mul_pd(a, b);
                if constexpr (K == Op::divide) value = _mm512_maskz_div_pd(mask, a, b);
            }
            _mm512_mask_storeu_pd(dst + 2 * i, mask, value);
        }
    }
}

} // namespace

template <Real T> bool interleaved(Op op, std::size_t n, T* dst, const T* x, const T* y) noexcept {
    switch (op) {
        case Op::add:
            apply<Op::add>(n, dst, x, y);
            break;
        case Op::subtract:
            apply<Op::subtract>(n, dst, x, y);
            break;
        case Op::multiply:
            apply<Op::multiply>(n, dst, x, y);
            break;
        case Op::divide:
            apply<Op::divide>(n, dst, x, y);
            break;
        case Op::sqrt:
            apply<Op::sqrt>(n, dst, x, y);
            break;
        default:
            return false;
    }
    return true;
}

template bool interleaved(Op, std::size_t, float*, const float*, const float*) noexcept;
template bool interleaved(Op, std::size_t, double*, const double*, const double*) noexcept;
} // namespace radix::backend::avx512
