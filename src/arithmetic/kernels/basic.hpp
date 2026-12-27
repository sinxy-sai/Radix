#pragma once

#include "dispatch.hpp"
#include "core/backend/simd/stream.hpp"

#include <immintrin.h>

namespace radix::backend::simd {

// The instruction sets use different mask and integer representations.
// Keep rounding, ties, NaN policy and broadcasting independent of those.
template <class L, Real T> struct Basic {
    using V = typename L::V;
    static constexpr auto lanes = sizeof(V) / sizeof(T);

    template <bool Max, bool IgnoreNaN> static V extreme(V x, V y) noexcept {
        // MIN/MAX pick the second operand on an unordered comparison or
        // a tie. Combine the encodings to order opposite signed zeros.
        const auto value = Max ? L::max(x, y) : L::min(x, y);
        const auto tie = Max ? L::both(x, y) : L::either(x, y);
        const auto ordered = L::choose(L::template cmp<_CMP_EQ_OQ>(x, y), tie, value);
        const auto test = IgnoreNaN ? y : x;
        return L::choose(L::template cmp<_CMP_UNORD_Q>(test, test), x, ordered);
    }

    static V clip(V x, V lo, V hi) noexcept { return extreme<false, false>(extreme<true, false>(x, lo), hi); }

    static V nextafter(V x, V y) noexcept {
        // IEEE encodings increase with magnitude. Zero moves to the
        // minimum subnormal with y's sign. An equal target wins even
        // for opposite zeros, and either NaN propagates its own payload.
        const auto zero = L::splat(0);
        const auto r =
            L::adjacent(x, L::template cmp<_CMP_LT_OQ>(x, zero), L::template cmp<_CMP_GT_OQ>(x, y));
        const auto moved = L::choose(L::template cmp<_CMP_EQ_OQ>(x, zero), L::copy_sign(L::tiny(), y), r);
        const auto result = L::choose(L::template cmp<_CMP_EQ_UQ>(x, y), y, moved);
        return L::choose(L::template cmp<_CMP_UNORD_Q>(x, x), x, result);
    }

    template <Op op> static V unary(V x) noexcept {
        if constexpr (op == Op::abs)
            return L::abs(x);
        else if constexpr (op == Op::negate)
            return L::flip(x, L::splat(-0.));
        else if constexpr (op == Op::rint)
            return L::template round<_MM_FROUND_TO_NEAREST_INT>(x);
        else if constexpr (op == Op::floor)
            return L::template round<_MM_FROUND_TO_NEG_INF>(x);
        else if constexpr (op == Op::ceil)
            return L::template round<_MM_FROUND_TO_POS_INF>(x);
        else if constexpr (op == Op::round) {
            const auto bias = L::copy_sign(L::splat(arithmetic::detail::round_bias(T{})), x);
            return L::template round<_MM_FROUND_TO_ZERO>(L::add(x, bias));
        } else {
            static_assert(op == Op::trunc);
            return L::template round<_MM_FROUND_TO_ZERO>(x);
        }
    }

    template <Op op> static V binary(V x, V y) noexcept {
        if constexpr (op == Op::add)
            return L::add(x, y);
        else if constexpr (op == Op::subtract)
            return L::sub(x, y);
        else if constexpr (op == Op::multiply)
            return L::mul(x, y);
        else if constexpr (op == Op::divide)
            return L::div(x, y);
        else if constexpr (op == Op::copysign)
            return L::copy_sign(x, y);
        else if constexpr (op == Op::nextafter)
            return nextafter(x, y);
        else {
            static_assert(op == Op::minimum || op == Op::maximum || op == Op::fmin || op == Op::fmax);
            constexpr bool max = op == Op::maximum || op == Op::fmax;
            constexpr bool ignore = op == Op::fmin || op == Op::fmax;
            return extreme<max, ignore>(x, y);
        }
    }

    template <Op op, bool BroadcastA = false, bool BroadcastB = false>
    static std::size_t blocks(VectorView<T> a, VectorView<T> b, std::span<T> out) noexcept {
        const auto end = out.size() / lanes * lanes;
        const auto group = [&](std::size_t i) {
            const auto x = BroadcastA ? L::splat(a[0]) : L::load(a.data() + i);
            if constexpr (tensor::arity(op) == 2) {
                const auto y = BroadcastB ? L::splat(b[0]) : L::load(b.data() + i);
                L::store(out.data() + i, binary<op>(x, y));
            } else {
                L::store(out.data() + i, unary<op>(x));
            }
        };
        // A single 32-byte load feeds the unrolled forward loop best.
        // Wider stores and multiple input streams are sensitive to page offsets.
        if constexpr (tensor::arity(op) == 1 && sizeof(V) == 32)
            forward_groups<lanes>(end, group);
        else
            stream_groups<lanes>(end, out, a, b, group);
        return end;
    }

    template <Op op> static std::size_t loop(VectorView<T> a, VectorView<T> b, std::span<T> out) noexcept {
        // A complete binary block can have at most one singleton input.
        if constexpr (tensor::arity(op) == 2) {
            if (a.size() == 1) return blocks<op, true, false>(a, b, out);
            if (b.size() == 1) return blocks<op, false, true>(a, b, out);
        }
        return blocks<op>(a, b, out);
    }

    static std::size_t prefix(Op op, VectorView<T> a, VectorView<T> b, std::span<T> out) noexcept {
        switch (op) {
            case Op::abs:
                return loop<Op::abs>(a, b, out);
            case Op::negate:
                return loop<Op::negate>(a, b, out);
            case Op::rint:
                return loop<Op::rint>(a, b, out);
            case Op::copysign:
                return loop<Op::copysign>(a, b, out);
            case Op::nextafter:
                return loop<Op::nextafter>(a, b, out);
            case Op::minimum:
                return loop<Op::minimum>(a, b, out);
            case Op::maximum:
                return loop<Op::maximum>(a, b, out);
            case Op::fmin:
                return loop<Op::fmin>(a, b, out);
            case Op::fmax:
                return loop<Op::fmax>(a, b, out);
            case Op::trunc:
                return loop<Op::trunc>(a, b, out);
            case Op::floor:
                return loop<Op::floor>(a, b, out);
            case Op::ceil:
                return loop<Op::ceil>(a, b, out);
            case Op::round:
                return loop<Op::round>(a, b, out);
            case Op::add:
                return loop<Op::add>(a, b, out);
            case Op::subtract:
                return loop<Op::subtract>(a, b, out);
            case Op::multiply:
                return loop<Op::multiply>(a, b, out);
            case Op::divide:
                return loop<Op::divide>(a, b, out);
            default:
                return 0;
        }
    }
};

} // namespace radix::backend::simd
