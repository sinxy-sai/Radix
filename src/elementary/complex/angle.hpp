#pragma once

#include "elementary/scalar/trig.hpp"
#include "elementary/scalar/fma.hpp"
#include "elementary/refinement/power_refine.hpp"

namespace radix::elementary::detail {

template <class Ops> RADIX_COLD Pair refined_angle(Pair n, Pair d, bool swap, bool negative) noexcept {
    const bool shift = n.hi > .5 * d.hi;
    double units = shift ? .5 : 0.;
    if (swap) units = 1. - units;
    if (negative) units = 2. - units;
    const auto v = shift ? math::quotient<Ops>(refinement::add(n, {-d.hi, -d.lo}), refinement::add(n, d))
                         : math::quotient<Ops>(n, d);
    const auto w = refine<Ops>(Series::arctangent, v);
    return math::offset(units, swap != negative ? Pair{-w.hi, -w.lo} : w);
}

// Angle magnitude for nonnegative numerators and positive denominators.
// Swap and sign describe the quadrant before reduction. Apply the optional
// logarithm base conversion before rounding the angle.
template <backend::Op Base, class Ops>
RADIX_KERNEL_INLINE double positive_angle(Pair n, Pair d, bool swap, bool negative) noexcept {
    const auto r = math::raw_quotient<Ops>(n, d);
    const auto phase = 2 * unsigned(negative) + swap;
    if constexpr (Ops::fused) {
        // Carry the unrounded polynomial correction through the
        // base change. Both endpoints include the residual of n/d.
        const auto t = raw_inverse_cell<false, Ops>(r, phase);
        const auto p = backend::grid::convert<Base, Ops>(t);
        const auto bounds = backend::grid::enclose<Ops>(p, std::abs(p.hi), 0x1p-62);
        if (same_rounding(bounds)) return std::abs(bounds.lower);
    } else {
        const auto t = inverse_cell<false, Ops>(r, phase);
        const auto p = math::log_result<Base, Ops>(t);
        if (within_limit(p, math::log_limit)) return std::abs(p.hi);
    }

    return math::log_result<Base, Ops>(refined_angle<Ops>(n, d, swap, negative)).hi;
}

} // namespace radix::elementary::detail
