#pragma once

#include "hyperbolic.hpp"
#include "elementary/tables/hyperbolic_table.hpp"
#include "polynomial.hpp"

namespace radix::backend::math {

inline constexpr double hyperbolic_grid_guard = 0x1p-61;

// r = |x| - n/32 is exact and |r| <= 1/64. The same reconstruction
// works for both functions by swapping the value and its derivative.
template <class Ops, class V>
RADIX_KERNEL_INLINE Split<V> shifted_hyperbolic(V r, Split<V> f, Split<V> g) noexcept {
    const V z = r * r;
    const V odd = Ops::madd(z, Ops::madd(z, V{1. / 362880}, V{1. / 5040}), V{1. / 120});
    const V even = Ops::madd(z, Ops::madd(z, V{1. / 40320}, V{1. / 720}), V{1. / 24});
    const V tail = (r * z * g.hi) * Ops::madd(z, odd, V{1. / 6}) + (z * z * f.hi) * even;
    const V p = r * g.hi;
    // At the origin f can be zero. Else |r*g| <= |f|.
    const auto first = fast_sum(f.hi, p);
    const auto second = add_product<Ops>(first.hi, f.hi, z * 0.5);
    const V linear = Ops::madd(r, g.lo, f.lo) + Ops::residual(r, g.hi, p);
    const V quadratic = Ops::madd(f.hi, Ops::residual(r, r, z), f.lo * z) * 0.5;
    return fast_sum(second.hi, (first.lo + second.lo) + ((linear + quadratic) + tail));
}

template <class Ops, class V> RADIX_KERNEL_INLINE Split<V> shifted_tanh(V r, Split<V> t) noexcept {
    constexpr double coefficients[]{-1. / 3,    2. / 15,         -17. / 315,
                                    62. / 2835, -1382. / 155925, 21844. / 6081075};
    const V z = r * r;
    const V tail = (r * z) * polynomial<Ops>(coefficients, z);
    const auto sum = fast_sum(t.hi, r);
    const auto product = add_product<Ops>(V{1.}, r, t.hi);
    const auto numerator = fast_sum(sum.hi, (sum.lo + t.lo) + tail);
    const auto denominator = fast_sum(product.hi, Ops::madd(t.hi, tail, product.lo + t.lo * r));
    return quotient<Ops>(numerator, denominator);
}

} // namespace radix::backend::math
