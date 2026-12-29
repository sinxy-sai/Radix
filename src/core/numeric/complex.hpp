#pragma once

#include "compensated.hpp"
#include <radix/core/types.hpp>

namespace radix::detail {
template <Real T> Complex<T> portable_multiply(Complex<T>, Complex<T>) noexcept;
template <Real T> Complex<T> portable_divide(Complex<T>, Complex<T>) noexcept;
#ifdef RADIX_HAS_FMA
Complex<double> fused_multiply(const Complex<double>&, const Complex<double>&) noexcept;
Complex<double> fused_divide(const Complex<double>&, const Complex<double>&) noexcept;
#endif
} // namespace radix::detail

namespace radix::numeric {

// Common scalar and vector test for (a*b + c*d) / (x*x + y*y).
// For binary64 restrict nonzero inputs to [2^-200, 2^200] in magnitude.
// All products, residuals and the final nonzero quotient are then normal.
template <class V> struct TwoProducts {
    V hi, lo, scale;
};

template <class Ops, class V> RADIX_KERNEL_INLINE TwoProducts<V> two_products(V a, V b, V c, V d) noexcept {
    const auto p = a * b, q = c * d;
    // Redistribute the rounded sum as in TwoSum. The two parts
    // s-z and z add to s exactly. FMA therefore recovers the product
    // errors and the addition residual in just two instructions.
    const auto s = p + q, z = s - p;
    const auto errors = Ops::error(a, b, s - z) + Ops::error(c, d, z);
    return {s, errors, Ops::abs(p) + Ops::abs(q)};
}

// Each FMA rounds a remainder of size O(u) times the absolute
// product sum. Including their addition costs only a few u^2 times
// that scale (u = 2^-53).
// Include an absolute guard for any underflow in a product or
// residual. Nonfinite terms leave a NaN residual and fail the test.
template <class Ops, class V> RADIX_KERNEL_INLINE Split<V> product_bounds(TwoProducts<V> x) noexcept {
    // If the two leading products cancel exactly away from
    // underflow, the low word is already their correctly rounded
    // sum: both FMA residuals are exact and TwoSum contributes zero.
    const auto radius = Ops::product_radius(x.hi, x.scale);
    return {x.hi + (x.lo - radius), x.hi + (x.lo + radius)};
}

template <class Ops, class V>
RADIX_KERNEL_INLINE Split<V> quotient_bounds(TwoProducts<V> n, TwoProducts<V> d, V inv) noexcept {
    const auto q = n.hi * inv;
    const auto residual = Ops::residual(q, d.hi, n.hi) + Ops::residual(q, d.lo, n.lo);
    // Including both FMA roundings, each low word loses
    // < 8*u^2 times its product scale. The positive denominator has no
    // cancellation, so |q|*d.scale <= (1+8*u)*n.scale. Rounding the
    // residual, its scaling and the guard itself costs < 128*u^2 more.
    // Enclose by 2048*u^2 and round both endpoints in one FMA each.
    const auto radius = n.scale * V(0x1p-95);
    return {Ops::fma(inv, residual - radius, q), Ops::fma(inv, residual + radius, q)};
}

} // namespace radix::numeric
