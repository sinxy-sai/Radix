#pragma once

#include <radix/core/types.hpp>
#include "core/numeric/compensated.hpp"

namespace radix::elementary::detail {

// The larger component is t = sqrt((hypot(x,y) + |x|)/2). Recover its
// correction from both squared residuals, then carry it through |y|/(2t).
// x and y here are absolute values. The caller restores signs and order.
template <Real R, class Ops, class V> RADIX_KERNEL_INLINE std::pair<V, V> root_parts(V x, V y) noexcept {
    const auto xx = x * x, yy = y * y;
    if constexpr (std::same_as<R, float>) {
        const auto r = Ops::root(xx + yy);
        const auto t = Ops::root(V(.5) * (r + x));
        return {t, V(.5) * y / t};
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
        const auto u = y * inv;
        const auto rem = Ops::difference(y, t + t, u);
        const auto v = Ops::madd(inv, Ops::difference(rem, dt + dt, u), u);
        return {t + dt, v};
    }
}

#ifdef RADIX_HAS_FMA
template <ComplexScalar T> std::size_t complex_sqrt256(const T* x, T* out, std::size_t count) noexcept;
#endif

} // namespace radix::elementary::detail
