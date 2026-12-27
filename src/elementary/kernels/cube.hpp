#pragma once

#include "core/backend/compensated.hpp"
#include "elementary/tables/cube_table.hpp"

namespace radix::backend::math {

// m in [1,8), m = center * 2^j * (1 + t), |t| <= 1/33.
// The first bound includes approximation, table and evaluation errors.
// The second covers the Newton remainder and compensated cube residual.
// Both bounds are checked with rational arithmetic in accuracy/bounds.py.
inline constexpr double cube_seed_guard = 0x1p-38;
inline constexpr double cube_step_guard = 0x1p-71;

template <class Ops, class V> RADIX_KERNEL_INLINE V cube_seed(V t, V base) noexcept {
    const auto& c = tables::cube_series;
    const V a = Ops::madd(t, V{c[1]}, V{c[0]});
    const V b = Ops::madd(t, V{c[3]}, V{c[2]});
    const V d = Ops::madd(t, V{c[5]}, V{c[4]});
    const V z = t * t;
    const V p = Ops::madd(z, Ops::madd(z, d, b), a);
    return Ops::madd(t, p, V{1.}) * base;
}

template <class Ops, class V> RADIX_KERNEL_INLINE V cube_correction(V m, V r) noexcept {
    const V p = r * r;
    const V low = Ops::residual(r, r, p);
    const V rest = Ops::difference(m, p, r) - low * r;
    return rest / (3. * p);
}

} // namespace radix::backend::math
