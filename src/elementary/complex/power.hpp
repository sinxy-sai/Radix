#pragma once

#include "angle.hpp"
#include "elementary/kernels/single/scalar.hpp"
#include "rotation.hpp"
#include "elementary/kernels/complex_power.hpp"

namespace radix::elementary::detail::complex_power {

template <class Ops, ComplexScalar T> T scalar(T z, T w) noexcept {
    using R = typename T::value_type;
    const double x = z.real(), y = z.imag(), a = w.real(), b = w.imag();
    const double ax = std::abs(x), ay = std::abs(y);
    if (!(ax >= minimum && ax <= maximum && ay >= minimum && ay <= maximum && std::abs(a) <= bound &&
          std::abs(b) <= bound && (a != 0. || b != 0.)))
        return refined(z, w);
    if constexpr (std::same_as<R, float>) {
        unsigned retry = 0;
        const auto [u, v] = widened<math::FloatScalar<Ops>>(x, y, a, b, retry);
        if (retry) return refined(z, w);
        return {R(u), R(v)};
    } else {
        const auto norm = square_radius<false, Ops>(x, y);
        const auto log = log_positive<Ops, true>(norm.hi);
        const bool swap = ay > ax;
        const auto r = math::raw_quotient<Ops>(Pair{swap ? ax : ay, 0.}, Pair{swap ? ay : ax, 0.});
        const auto t = inverse_cell<false, Ops>(r, 2 * unsigned(x < 0.) + swap);
        const auto angle = (std::signbit(t.hi) == std::signbit(y)) ? t : rotation::negate(t);
        const auto e = reduce<Ops>(norm, log, angle, a, b);
        const double energy = std::abs(e.scale.hi), phase = std::abs(e.phase.hi);
        if (energy > scale_limit || phase > phase_limit) return refined(z, w);
        const auto f = rotation::factors<ComplexOp::exp, Ops>(e.scale.hi);
        const auto p = rotation::phases<Ops>(e.phase);
        bool retry = false;
        const auto [u, v] = products<Ops>(e, p, f.first, 1. + energy + phase,
                                          [&](double lo, double hi) { retry |= lo != hi; });
        if (retry) return refined(z, w);
        return {R(u), R(v)};
    }
}

} // namespace radix::elementary::detail::complex_power
