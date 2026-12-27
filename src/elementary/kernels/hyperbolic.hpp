#pragma once

#include "core/backend/compensated.hpp"
#include "core/backend/operations.hpp"

namespace radix::backend::math {

inline constexpr double hyperbolic_limit = 0x1.fcp-54;
inline constexpr double hyperbolic_guard = 0x1p-61;
inline constexpr double hyperbolic_refined = 0x1p-79;
inline constexpr double hyperbolic_floor = 0x1p-92;

template <Op K>
inline constexpr bool hyperbolic =
    K == Op::sinh || K == Op::cosh || K == Op::tanh || K == Op::asinh || K == Op::acosh || K == Op::atanh;

template <Op K> inline constexpr bool inverse_hyperbolic = K == Op::asinh || K == Op::acosh || K == Op::atanh;

// u = expm1(x), or expm1(2*x) for tanh. No subtraction of nearly
// equal exponentials. In cosh the small difference is added to one.
template <Op K, class Ops, class V> RADIX_KERNEL_INLINE Split<V> from_expm1(Split<V> u) noexcept {
    const auto d = sum(u.hi, V{K == Op::tanh ? 2. : 1.});
    const auto q = quotient<Ops>(u, fast_sum(d.hi, d.lo + u.lo));
    if constexpr (K == Op::tanh)
        return q;
    else if constexpr (K == Op::sinh) {
        const auto s = fast_sum(u.hi, q.hi);
        return fast_sum(s.hi * 0.5, (s.lo + (u.lo + q.lo)) * 0.5);
    } else {
        const auto s = fast_sum(u.hi, V{0.} - q.hi);
        const auto t = sum(V{1.}, s.hi * 0.5);
        return fast_sum(t.hi, t.lo + (s.lo + (u.lo - q.lo)) * 0.5);
    }
}

// Compute x + sqrt(x*x +/- 1) or (1+x)/(1-x) as two words.
// In particular normalize the square before taking the root near 1.
template <Op K, class Ops, class V, class Sqrt>
RADIX_KERNEL_INLINE Split<V> hyperbolic_argument(V x, Sqrt root) noexcept {
    if constexpr (K == Op::atanh) {
        return quotient<Ops>(fast_sum(V{1.}, x), fast_sum(V{1.}, V{0.} - x));
    } else {
        const V p = x * x;
        const auto a = sum(p, V{K == Op::asinh ? 1. : -1.});
        const auto s = fast_sum(a.hi, a.lo + Ops::residual(x, x, p));
        const V r = root(s.hi);
        const V dr = (Ops::difference(s.hi, r, r) + s.lo) / (r + r);
        const auto u = K == Op::asinh ? fast_sum(r, x) : fast_sum(x, r);
        return fast_sum(u.hi, u.lo + dr);
    }
}

template <Op K, class V> RADIX_KERNEL_INLINE Split<V> from_log(Split<V> l, Split<V> u) noexcept {
    const auto v = fast_sum(l.hi, l.lo + u.lo / u.hi);
    if constexpr (K == Op::atanh)
        return {v.hi * 0.5, v.lo * 0.5};
    else
        return v;
}

} // namespace radix::backend::math
