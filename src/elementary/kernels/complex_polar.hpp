#pragma once

#include "elementary/scalar/log.hpp"
#include "elementary/tables/inverse_table.hpp"
#include "single/angles.hpp"
#include "single/power.hpp"

namespace radix::elementary::detail {

// Both the squared norm and the positive argument of log1p are
// represented as a leading word and an absolute correction. Include
// the derivative before testing the rounding of either logarithm.
template <backend::Op K, class Ops>
RADIX_KERNEL_INLINE grid::Endpoints<double> polar_log_bounds(LogPair a) noexcept {
    const auto l = grid_log<Ops>(a.hi);
    const auto p = grid::convert<K, Ops>(LogPair{l.value.hi, l.value.lo + a.lo / a.hi});
    const auto weight = Ops::madd(std::abs(p.hi), 0x1p-21, l.square);
    return grid::enclose<Ops>(p, weight, 0x1p-48);
}

// Widened binary32 components. Scalar FMA can index the angle cells
// directly. The vector path keeps the octant reduction and polynomial.
template <class S, class V> RADIX_KERNEL_INLINE V widened_angle(V y, V x) noexcept {
    const V a = S::abs(x), n = S::minimum(y, a), d = S::maximum(y, a);
    const auto swap = S::less(a, y);
    if constexpr (std::same_as<V, double> && S::fused) {
        const double u = n / d;
        const auto index = static_cast<int>(128. * u);
        const auto& cell = backend::tables::atan_cells[index];
        const auto phase = 2 * unsigned(x < 0.) + swap;
        const auto base = backend::tables::atan_values[index * 4 + phase].hi;
        return S::abs(backend::math::float_arc<S>(u, cell, base));
    } else
        return backend::math::float_argument<true, S>(n, d, swap, x);
}

// For a positive increment below 1/256 use x itself. The omitted
// alternating tail is at most x^7/7, within the narrowing guard.
template <backend::Op K, class S, class V> RADIX_KERNEL_INLINE V widened_log(V x, V a) noexcept {
    using backend::Op;
    if constexpr (std::same_as<V, double> && S::fused) {
        if constexpr (K == Op::log1p) {
            if (x < 0x1p-8) {
                constexpr double c[]{1., -.5, 1. / 3, -.25, .2, -1. / 6};
                return x * backend::math::polynomial<S>(c, x);
            }
        }
        const auto top = static_cast<unsigned>(std::bit_cast<std::uint64_t>(a) >> grid::log_shift);
        const auto [r, base, extra] = log_parts<Op::log, S>(a, top);
        const double p = backend::math::float_log_value<S>(r, base, extra);
        constexpr double scale = K == Op::log2    ? backend::exp_constants::inv_ln2
                                 : K == Op::log10 ? backend::math::log10_e
                                                  : 1.;
        return p * scale;
    } else
        return backend::math::float_logarithm<K, S>(x, a);
}

} // namespace radix::elementary::detail
