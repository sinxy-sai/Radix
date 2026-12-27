#pragma once

#include "power.hpp"
#include "angles.hpp"
#include "circle.hpp"
#include <bit>
#include <span>

namespace radix::backend::math {

// Shared dispatch for binary32 kernels with widened binary64 arithmetic.
// Each evaluator stores provisional results and returns a mask for scalar repair.
template <Op K, class Ops>
std::size_t float_batch(VectorView<float> a, VectorView<float> b, std::span<float> out, Unary<float> unary,
                        Binary<float> binary) noexcept {
    constexpr bool two = K == Op::pow || K == Op::atan2;
    using D = typename Ops::Vector;
    const auto end = out.size() / Ops::width * Ops::width;
    for (std::size_t i = 0; i < end; i += Ops::width) {
        const D x = Ops::template load<two>(a, i);
        const D y = two ? Ops::template load<true>(b, i) : D{0.};
        unsigned mask;
        if constexpr (K == Op::asin || K == Op::acos)
            mask = float_inverse<K, Ops>(x, out.data() + i);
        else if constexpr (K == Op::atan || K == Op::atan2)
            mask = float_angle<K, Ops>(x, y, out.data() + i);
        else if constexpr (K == Op::sinpi || K == Op::cospi)
            mask = float_turn<K, Ops>(x, out.data() + i);
        else if constexpr (circle_family<K>) {
            const FloatReduction<Ops> step(x);
            if constexpr (K == Op::tan)
                mask = step.tangent(out.data() + i);
            else
                mask = step.template store<K == Op::cos>(out.data() + i);
        } else
            mask = float_power<K, Ops>(x, y, out.data() + i);
        while (mask) {
            const auto j = i + std::countr_zero(mask);
            if constexpr (two)
                out[j] = binary(a[a.size() == 1 ? 0 : j], b[b.size() == 1 ? 0 : j]);
            else
                out[j] = unary(a[j]);
            mask &= mask - 1;
        }
    }
    return end;
}

} // namespace radix::backend::math
