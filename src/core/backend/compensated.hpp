#pragma once

#include "core/numeric/compensated.hpp"

namespace radix::backend::math {

using numeric::Split;
using numeric::rounding_bias;
using numeric::sum;
using numeric::fast_sum;
using numeric::leading;
using numeric::product_error;

struct Portable {
    static constexpr bool fused = false;

    template<class V>
    static RADIX_KERNEL_INLINE V madd(const V& a, const V& b, const V& c) noexcept {
        return a * b + c;
    }

    template<class V>
    static RADIX_KERNEL_INLINE V residual(const V& a, const V& b, const V& p) noexcept {
        return product_error(a, b, p);
    }

    // For division and square-root correction, x is close to a*b.
    template<class V>
    static RADIX_KERNEL_INLINE V difference(const V& x, const V& a, const V& b) noexcept {
        const V p = a * b;
        return (x - p) - product_error(a, b, p);
    }
};

// Leave the rounded product on the short path. Polynomial tails can start
// on it without waiting for the residual or a second rounding.
template<class Ops, class V>
RADIX_KERNEL_INLINE Split<V> raw_product(const Split<V>& a, const Split<V>& b) noexcept {
    const V p = a.hi * b.hi;
    const V e = Ops::residual(a.hi, b.hi, p) + (a.hi * b.lo + a.lo * b.hi);
    return {p, e};
}

template<class Ops = Portable, class V>
RADIX_KERNEL_INLINE Split<V> multiply(const Split<V>& a, const Split<V>& b) noexcept {
    const auto p = raw_product<Ops>(a, b);
    return fast_sum(p.hi, p.lo);
}

// Used where subtracting the leading sum from c is exact (including c=0).
template<class Ops, class V>
RADIX_KERNEL_INLINE Split<V> add_product(const V& c, const V& a, const V& b) noexcept {
    if constexpr (Ops::fused) {
        const V hi = Ops::madd(a, b, c);
        return {hi, Ops::madd(a, b, c - hi)};
    } else {
        const V p = a * b;
        const auto s = fast_sum(c, p);
        return {s.hi, s.lo + Ops::residual(a, b, p)};
    }
}

// Correct the quotient using both low words. The divisor must have
// a normal reciprocal, and the leading quotient must be normal.
template<class Ops, class V>
RADIX_KERNEL_INLINE Split<V> raw_quotient(const Split<V>& a, const Split<V>& b) noexcept {
    // Reduced denominators have a normal reciprocal. The correction
    // removes the first-order error of the reciprocal as well as that
    // of the product. Reuse it instead of issuing a second division.
    const V inverse = V{1.} / b.hi;
    const V q = a.hi * inverse;
    const V error = Ops::difference(a.hi, q, b.hi) + (a.lo - q * b.lo);
    return {q, error * inverse};
}

template<class Ops, class V>
RADIX_KERNEL_INLINE Split<V> quotient(const Split<V>& a, const Split<V>& b) noexcept {
    const auto p = raw_quotient<Ops>(a, b);
    return fast_sum(p.hi, p.lo);
}

}  // namespace radix::backend::math
