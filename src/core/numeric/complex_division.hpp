#pragma once

#include "compensated.hpp"

namespace radix::numeric {

// Common scalar and vector test for (a*b + c*d) / (x*x + y*y).
// For binary64 restrict nonzero inputs to [2^-200, 2^200] in magnitude.
// All products, residuals and the final nonzero quotient are then normal.
template <class V> struct TwoProducts {
    V hi, lo, scale;
};

template <class Ops, class V> RADIX_KERNEL_INLINE TwoProducts<V> two_products(V a, V b, V c, V d) noexcept {
    const auto p = a * b, q = c * d;
    const auto total = sum(p, q);
    const auto errors = Ops::fma(a, b, V(0.) - p) + Ops::fma(c, d, V(0.) - q);
    return {total.hi, total.lo + errors, Ops::abs(p) + Ops::abs(q)};
}

template <class Ops, class V>
RADIX_KERNEL_INLINE Split<V> quotient_bounds(TwoProducts<V> n, TwoProducts<V> d, V inv) noexcept {
    const auto q = n.hi * inv;
    const auto residual = Ops::fma(V(0.) - q, d.hi, n.hi) + Ops::fma(V(0.) - q, d.lo, n.lo);
    // TwoSum and the product residuals are exact. Each low word loses
    // < 8*u^2 times its product scale. The positive denominator has no
    // cancellation, so |q|*d.scale <= (1+8*u)*n.scale. Rounding the
    // residual, its scaling and the guard itself costs < 128*u^2 more.
    // Enclose by 2048*u^2 and round both endpoints in one FMA each.
    const auto radius = n.scale * V(0x1p-95);
    return {Ops::fma(inv, residual - radius, q), Ops::fma(inv, residual + radius, q)};
}

} // namespace radix::numeric
