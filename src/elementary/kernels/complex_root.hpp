#pragma once

#include <radix/core/types.hpp>
#include "core/numeric/compensated.hpp"

namespace radix::elementary::detail::complex_root {

template <class V> struct Parts {
    numeric::Split<V> large, small;
};

// For x=|Re z| and y=|Im z| the larger component has magnitude
// t = sqrt((hypot(x,y)+x)/2). Carry both square residuals into
// the quotient u=y/(2t). The numerator can be scaled independently
// of the radius when the smaller component would underflow.
template <Real R, class Ops, class V> RADIX_KERNEL_INLINE Parts<V> parts(V x, V y, V numerator) noexcept {
    const auto xx = x * x, yy = y * y;
    if constexpr (std::same_as<R, float>) {
        const auto r = Ops::root(xx + yy);
        const auto t = Ops::root(V(.5) * (r + x));
        return {{t, V(0.)}, {V(.5) * numerator / t, V(0.)}};
    } else {
        const auto z = numeric::sum(xx, yy);
        const auto r = Ops::root(z.hi);
        const auto lo = z.lo + (Ops::residual(x, x, xx) + Ops::residual(y, y, yy));
        const auto dr = (Ops::difference(z.hi, r, r) + lo) * V(.25) / r;
        const auto a = numeric::fast_sum(r, x);
        const auto h = V(.5) * a.hi;
        const auto t = Ops::root(h);
        const auto e = Ops::difference(h, t, t) + (V(.5) * a.lo + dr);
        const auto inv = V(.5) / t, dt = e * inv;
        const auto u = numerator * inv;
        const auto rem = Ops::difference(numerator, t + t, u);
        const auto du = inv * Ops::difference(rem, dt + dt, u);
        return {{t, dt}, {u, du}};
    }
}

// Widened binary32 inputs have exact squares. Only the sum, two
// square roots and the division contribute first-order rounding error.
// For the corrected binary64 values, allow for the second-order
// terms in dt and du before adding them back. Do the last addition
// directly on both endpoints to avoid rounding an intermediate sum.
template <Real R, class Ops, class V>
RADIX_KERNEL_INLINE std::pair<V, V> endpoints(numeric::Split<V> v) noexcept {
    if constexpr (std::same_as<R, float>) {
        constexpr double margin = 0x1p-48;
        return {v.hi * (1. - margin), v.hi * (1. + margin)};
    } else {
        constexpr double margin = 0x1p-78;
        return {v.hi + Ops::madd(v.hi, V(-margin), v.lo), v.hi + Ops::madd(v.hi, V(margin), v.lo)};
    }
}

#ifdef RADIX_HAS_FMA
template <ComplexScalar T> T fused(T z) noexcept;
template <ComplexScalar T> void batch(const T* x, T* out, std::size_t count) noexcept;
#endif

} // namespace radix::elementary::detail::complex_root
