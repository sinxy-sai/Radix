#pragma once

#include "compensated.hpp"
#include "log_tables.hpp"

namespace radix::backend::math {

// x = 2^k m. Round m to c = 1 + i/64, so |(m-c)/c| <= 1/128.
// The leading part of r has at most 26 bits and c at most 7. Recover
// the quotient residual without a division or a software FMA.
template<class V>
RADIX_KERNEL_INLINE Split<V> log_kernel(const V& k, const V& m, const V& c, const V& inverse,
                                       const V& head, const V& tail) noexcept {
    const V d = m - c;
    const V r = d * inverse;
    const V h = leading(r);
    const V delta = ((d - h * c) - (r - h) * c) * inverse;
    const V z = r * r;
    const V zl = ((h * h - z) + (h + h) * (r - h)) + (r - h) * (r - h);
    // log1p(r) through r^11. Separate the leading terms to keep their
    // rounding errors out of the product y*log(x) for large y.
    const V w = z * z;
    const V p3 = (1. / 3 - r * 0.25) + z * (1. / 5 - r * (1. / 6));
    const V p7 = (1. / 7 - r * 0.125) + z * (1. / 9 - r * 0.1);
    const V small = r * z * (p3 + w * (p7 + w * (1. / 11)));
    const V correction = (delta - delta * r) - zl * 0.5;
    // Both heads are multiples of 2^-36. This sum is exact for every k.
    const V base = k * tables::log_hi[64] + head;
    const V extra = k * tables::log_lo[64] + tail;
    const auto a = sum(base, r);
    const auto b = fast_sum(a.hi, z * -0.5);
    return fast_sum(b.hi, b.lo + (a.lo + (extra + (correction + small))));
}

// Reconstruct exp(x) for pow. n is the nearest multiple of ln(2)/32
// in units of that step. The reduced argument is smaller than 0.011.
template<class V>
RADIX_KERNEL_INLINE V pow_kernel(const Split<V>& x, const V& n, const V& head, const V& tail) noexcept {
    // The low part of n*ln(2)/32 can reach 1e-8. Combine it before
    // squaring, otherwise the mixed terms are visible after scaling.
    const V a = (x.hi - n * (tables::log_hi[64] / 32))
              + (x.lo - n * (tables::log_lo[64] / 32));
    const V z = a * a;
    const V p2 = (0.5 + a * (1. / 6)) + z * (1. / 24 + a * (1. / 120));
    const V p6 = (1. / 720 + a * (1. / 5040)) + z * (1. / 40320);
    const V small = z * (p2 + z * z * p6);
    return head + (head * a + (tail + head * small));
}

}  // namespace radix::backend::math
