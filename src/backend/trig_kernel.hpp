#pragma once

#include "compensated.hpp"
#include "polynomial.hpp"
#include <radix/core/constants.hpp>

namespace radix::backend::math {

inline constexpr double half_pi = constants::pi<double> / 2;
inline constexpr double half_pi_low = 0x1.1a62633145c07p-54;
inline constexpr double two_over_pi = 0x1.45f306dc9c883p-1;

// For |x| < 2^20, n has <= 20 bits. The first two parts have 31 and
// 32 significant bits. Both products are exact. If |first| < |middle|,
// first lies on a coarser grid and their sum fits in 53 bits exactly.
template<class V>
inline Split<V> subtract_quadrants(const V& x, const V& n) noexcept {
    const V first = x - n * 0x1.921fb544p+0;
    const auto r = fast_sum(first, n * -0x1.0b4611a6p-34);
    return fast_sum(r.hi, r.lo - n * 0x1.3198a2e037073p-69);
}

// x + x^3 (c3 + z*c5 + z^2*p(z)), z=x^2. The leading products
// and the tail can run concurrently. Accumulate the low words once.
template<class Ops, class V>
RADIX_KERNEL_INLINE Split<V> odd_series(const Split<V>& x, const Split<V>& z,
                                        double c3, double c3lo, double c5, double c5lo,
                                        const V& tail) noexcept {
    const auto lead = add_product<Ops>(V{c3}, z.hi, V{c5});
    const V low = (lead.lo + c3lo) + Ops::madd(z.hi, V{c5lo}, z.lo * c5);
    const auto cube = raw_product<Ops>(x, z);
    const V delta = cube.hi * lead.hi;
    const V w = z.hi * z.hi;
    const V high = Ops::madd(w, tail, lead.hi);
    const V extra = Ops::madd(w, tail, Ops::madd(z.hi * (z.lo + z.lo), tail, low));
    const V error = Ops::madd(cube.lo, high, Ops::residual(cube.hi, lead.hi, delta));
    const auto a = fast_sum(x.hi, delta);
    return fast_sum(a.hi, (a.lo + x.lo) + Ops::madd(cube.hi, extra, error));
}

template<class Ops, class V>
RADIX_KERNEL_INLINE Split<V> sine(const Split<V>& x, const Split<V>& z) noexcept {
    return odd_series<Ops>(x, z, -1. / 6, -0x1.5555555555555p-57,
                           1. / 120, 0x1.1111111111111p-63, polynomial<Ops>(tables::sin_tail, z.hi));
}

template<class Ops, class V>
RADIX_KERNEL_INLINE Split<V> cosine(const Split<V>& z) noexcept {
    const V p = polynomial<Ops>(tables::cos_tail, z.hi);
    const auto a = fast_sum(V{1.0}, z.hi * -0.5);
    const auto fourth = raw_product<Ops>(z, z);
    const auto b = raw_product<Ops>(fourth, Split<V>{1. / 24, 0x1.5555555555555p-59});
    const auto c4 = fast_sum(a.hi, b.hi);
    const V correction = Ops::madd(fourth.hi, z.hi * p,
                                    Ops::madd(fourth.lo * z.hi + fourth.hi * z.lo, p, b.lo));
    return fast_sum(c4.hi, (c4.lo + (a.lo - z.lo * 0.5)) + correction);
}

// For tangent the two rounded series alone can introduce several ULPs,
// particularly near a pole. Apply one correction using both low parts.
template<class Ops, class V>
RADIX_KERNEL_INLINE Split<V> quotient(const Split<V>& a, const Split<V>& b) noexcept {
    const V q = a.hi / b.hi;
    const V error = Ops::difference(a.hi, q, b.hi) + (a.lo - q * b.lo);
    return fast_sum(q, error / b.hi);
}

// Add a multiple of pi/2 before rounding to one double.
template<class V>
inline Split<V> offset(double units, const Split<V>& x) noexcept {
    const auto a = sum(V{units * half_pi}, x.hi);
    return fast_sum(a.hi, a.lo + (units * half_pi_low + x.lo));
}

// |x| <= tan(pi/8).
template<class Ops, class V>
RADIX_KERNEL_INLINE Split<V> atan_small(const Split<V>& x) noexcept {
    const auto z = raw_product<Ops>(x, x);
    return odd_series<Ops>(x, z, -1. / 3, -0x1.5555555555555p-56,
                           1. / 5, -0x1.999999999999ap-57, polynomial<Ops>(tables::atan_tail, z.hi));
}

// asin(x) for 0 <= x <= 1/2.
template<class Ops, class V>
RADIX_KERNEL_INLINE Split<V> asin_small(const Split<V>& x) noexcept {
    const auto z = raw_product<Ops>(x, x);
    return odd_series<Ops>(x, z, 1. / 6, 0x1.5555555555555p-57,
                           3. / 40, 0x1.999999999999ap-59, polynomial<Ops>(tables::asin_tail, z.hi));
}

template<class Ops, class V>
inline Split<V> corrected_root(const V& t, const V& s) noexcept {
    return {s, Ops::difference(t, s, s) / (2. * s)};
}

}  // namespace radix::backend::math
