#pragma once

#include "core/compiler.hpp"

namespace radix::numeric {

// Adding this to a bounded step rounds to a nearby integer. In binary64
// the low bits retain the quadrant or table index, even for negative steps.
inline constexpr double rounding_bias = 0x1.8p52;

// Both scalar doubles and AVX2 lanes use this evaluation order. Reassociation
// and implicit contraction would erase the residuals below.
template<class V>
struct Split {
    V hi, lo;
};

template<class V>
inline Split<V> sum(const V& a, const V& b) noexcept {
    const V s = a + b;
    const V v = s - a;
    return {s, (a - (s - v)) + (b - v)};
}

// Requires |a| >= |b|, or exact addition and recovery of b.
template<class V>
inline Split<V> fast_sum(const V& a, const V& b) noexcept {
    const V s = a + b;
    return {s, b - (s - a)};
}

// Dekker splitting. Callers reduce the arguments before multiplying, so
// the intermediate product by 2^27+1 cannot overflow.
template<class V>
inline V leading(const V& x) noexcept {
    const V t = x * 0x1.0000002p27;
    return t - (t - x);
}

template<class V>
RADIX_KERNEL_INLINE V product_error(const V& a, const V& b, const V& product) noexcept {
    const V ah = leading(a), bh = leading(b);
    const V al = a - ah, bl = b - bh;
    return (((ah * bh - product) + ah * bl) + al * bh) + al * bl;
}

}  // namespace radix::numeric
