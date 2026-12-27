#pragma once

#include "dispatch.hpp"
#include "core/compiler.hpp"

#include <radix/arithmetic.hpp>
#include <bit>
#include <immintrin.h>

namespace radix::backend::simd {

// Truncating, nearest and floor division share an integral quotient and
// one fused residual. The scalar fallback always sees the original pair,
// even when either (or both) of the outputs alias an input.
template <class L, Real T> struct Remainder {
    using V = typename L::V;
    static constexpr auto lanes = sizeof(V) / sizeof(T);
    static constexpr bool wide = sizeof(V) == 64;

    static V residual(V a, V q, V b) noexcept {
        if constexpr (wide) {
            if constexpr (std::same_as<T, float>)
                return _mm512_fnmadd_ps(q, b, a);
            else
                return _mm512_fnmadd_pd(q, b, a);
        } else if constexpr (std::same_as<T, float>)
            return _mm256_fnmadd_ps(q, b, a);
        else
            return _mm256_fnmadd_pd(q, b, a);
    }

    static unsigned mask(auto condition) noexcept {
        if constexpr (wide)
            return condition;
        else
            return L::mask(condition);
    }

    // The residual of an integral quotient lies on the grid of the
    // smaller operand. Inside [0,b) it is exact. Negative encodings and
    // nonfinite residuals sort above every positive finite divisor.
    static unsigned outside(V r, V b) noexcept {
        if constexpr (!wide)
            return L::mask(L::either(r, L::template cmp<_CMP_NLT_UQ>(r, b)));
        else if constexpr (std::same_as<T, float>)
            return _mm512_cmp_epu32_mask(L::bits(r), L::bits(b), _MM_CMPINT_NLT);
        else
            return _mm512_cmp_epu64_mask(L::bits(r), L::bits(b), _MM_CMPINT_NLT);
    }

    template <Op op, bool Pair>
    static RADIX_COLD void repair(unsigned bad, V x, V y, T* out, T* second) noexcept {
        alignas(sizeof(V)) T xs[lanes], ys[lanes];
        L::store(xs, x);
        L::store(ys, y);
        while (bad) {
            const auto j = std::countr_zero(bad);
            const auto u = xs[j], v = ys[j];
            if constexpr (op == Op::fmod || op == Op::ieee_remainder)
                out[j] = arithmetic::detail::integer_remainder<op == Op::ieee_remainder>(u, v);
            else if constexpr (Pair) {
                const auto [q, r] = arithmetic::divmod(u, v);
                out[j] = q;
                second[j] = r;
            } else if constexpr (op == Op::floor_divide)
                out[j] = arithmetic::floor_divide(u, v);
            else
                out[j] = arithmetic::remainder(u, v);
            bad &= bad - 1;
        }
    }

    template <Op op, bool Pair> static RADIX_KERNEL_INLINE void group(V x, V y, T* out, T* second) noexcept {
        constexpr auto mode = op == Op::ieee_remainder ? _MM_FROUND_TO_NEAREST_INT : _MM_FROUND_TO_ZERO;
        const auto sign = L::splat(-T{}), zero = L::splat(T{});
        const auto a = L::abs(x), b = L::abs(y);
        const auto q = L::template round<mode>(L::div(a, b));
        const auto r = residual(a, q, b);
        const auto rx = L::flip(r, L::both(x, sign));
        unsigned bad;
        if constexpr (op == Op::ieee_remainder) {
            // Subtraction tests |r| < b/2 without underflow. Exact ties
            // require the scalar even-quotient rule.
            const auto magnitude = L::abs(r);
            bad = mask(L::template cmp<_CMP_NLT_UQ>(magnitude, L::sub(b, magnitude)));
            L::store(out, rx);
        } else {
            bad = outside(r, b);
            if constexpr (op == Op::fmod) {
                L::store(out, rx);
            } else {
                const auto exact = L::template cmp<_CMP_EQ_OQ>(r, zero);
                const auto signs = L::flip(x, y);
                const auto adjust = [&] {
                    if constexpr (wide)
                        return L::template cmp<_CMP_LT_OQ>(L::copy_sign(r, signs), zero);
                    else
                        return L::remove(exact, signs);
                }();
                if constexpr (op == Op::floor_divide) {
                    // Wider quotient spacings need the scalar midpoint test.
                    constexpr T bound = std::same_as<T, float> ? T(0x1p24) : T(0x1p53);
                    bad |= mask(L::template cmp<_CMP_NLT_UQ>(q, L::splat(bound)));
                    const auto quotient = L::flip(q, L::both(signs, sign));
                    L::store(out, L::choose(adjust, L::sub(quotient, L::splat(T{1})), quotient));
                }
                if constexpr (op == Op::remainder || Pair) {
                    const auto rem = L::add(rx, L::choose(adjust, y, zero));
                    L::store(Pair ? second : out, L::choose(exact, L::both(y, sign), rem));
                }
            }
        }
        if (bad) repair<op, Pair>(bad, x, y, out, second);
    }

    template <Op op, bool Pair, bool Left, bool Right>
    static std::size_t blocks(VectorView<T> a, VectorView<T> b, std::span<T> out,
                              std::span<T> second) noexcept {
        const auto end = out.size() / lanes * lanes;
        for (std::size_t i = 0; i < end; i += lanes) {
            const auto x = Left ? L::splat(a[0]) : L::load(a.data() + i);
            const auto y = Right ? L::splat(b[0]) : L::load(b.data() + i);
            group<op, Pair>(x, y, out.data() + i, Pair ? second.data() + i : nullptr);
        }
        return end;
    }

    template <Op op, bool Pair = false>
    static std::size_t loop(VectorView<T> a, VectorView<T> b, std::span<T> out,
                            std::span<T> second = {}) noexcept {
        if (a.size() == 1) return blocks<op, Pair, true, false>(a, b, out, second);
        if (b.size() == 1) return blocks<op, Pair, false, true>(a, b, out, second);
        return blocks<op, Pair, false, false>(a, b, out, second);
    }

    static std::size_t prefix(Op op, VectorView<T> a, VectorView<T> b, std::span<T> out,
                              std::span<T> second) noexcept {
        switch (op) {
            case Op::fmod:
                return loop<Op::fmod>(a, b, out);
            case Op::ieee_remainder:
                return loop<Op::ieee_remainder>(a, b, out);
            case Op::remainder:
                return loop<Op::remainder>(a, b, out);
            case Op::floor_divide:
                if (second.empty()) return loop<Op::floor_divide>(a, b, out);
                return loop<Op::floor_divide, true>(a, b, out, second);
            default:
                return 0;
        }
    }
};

} // namespace radix::backend::simd
