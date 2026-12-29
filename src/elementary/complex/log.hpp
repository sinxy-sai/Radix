#pragma once

#include "angle.hpp"
#include "elementary/refinement/narrow.hpp"
#include "elementary/kernels/single/scalar.hpp"
#include "elementary/kernels/complex_log.hpp"

namespace radix::elementary::detail {

#ifdef RADIX_HAS_FMA
template <backend::Op K, ComplexScalar T> T fused_log(T z) noexcept;
#endif

// Resolve phase and log radius in one scalar dispatch. Ordinary normal
// inputs keep both operands and the low word of 1+x in registers.
template <backend::Op K, class Ops, ComplexScalar T> RADIX_KERNEL_INLINE T log_value(T z) noexcept {
    using backend::Op;
    using R = typename T::value_type;
    constexpr auto base = K == Op::log1p ? Op::log : K;
    const double x = z.real(), y = z.imag();
    if constexpr (std::same_as<R, float>) {
        unsigned mask = 0;
        const auto [r, phase] = float_complex_log<K, math::FloatScalar<Ops>>(x, y, mask);
        if (!mask) return {R(r), R(phase)};
    }
    // Only the ambiguous binary32 lanes reach the full-precision path.
    const auto result = [=](double r, double phase) -> T {
        if constexpr (std::same_as<R, float>) {
            if (single_midpoint(r)) r = exact_log_component(K, x, y, false, true);
            if (single_midpoint(phase)) {
                if constexpr (K == Op::log)
                    phase = resolve_midpoint(Op::atan2, phase, y, x);
                else
                    phase = exact_log_component(K, x, y, true, true);
            }
        }
        return {R(r), R(phase)};
    };
    const Pair a = K == Op::log1p ? math::sum(1., x) : Pair{x, 0.};
    const double ax = std::abs(a.hi), ay = std::abs(y);
    const double radius = log_radius<K, Ops>(x, y);
    if (!(ax >= 0x1p-300 && ax <= 0x1p300 && ay >= 0x1p-300 && ay <= 0x1p300))
        return result(radius, log_angle<K>(x, y));
    const bool swap = ay > ax;
    const double lo = a.hi < 0. ? -a.lo : a.lo;
    using S = math::FloatScalar<Ops>;
    const Pair n{S::minimum(ax, ay), swap ? lo : 0.}, d{S::maximum(ax, ay), swap ? 0. : lo};
    const auto p = positive_angle<base, Ops>(n, d, swap, a.hi < 0.);
    return result(radius, copy_sign<Ops>(p, y));
}

} // namespace radix::elementary::detail
