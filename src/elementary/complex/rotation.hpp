#pragma once

#include "elementary/kernels/complex_rotation.hpp"
#include <radix/elementary.hpp>
#include <radix/core/traits.hpp>
#include "elementary/refinement/power_refine.hpp"
#include "elementary/refinement/reduction.hpp"
#include "elementary/scalar/sign.hpp"

namespace radix::elementary::detail::rotation {
using Pair = Split<double>;

inline Pair negate(Pair x) noexcept {
    return {-x.hi, -x.lo};
}

template <ComplexOp K> RADIX_COLD RotationResult exceptional(Complex<double> z) noexcept;
template <ComplexOp K> RADIX_COLD RotationResult refine_products(double y, double x) noexcept;
#ifdef RADIX_HAS_FMA
template <ComplexOp K> RotationResult fused(Complex<double> z) noexcept;
#endif

template <class Ops> inline Parts<double> refined_phase(ReducedAngle angle, bool negative) noexcept {
    auto s = refine<Ops>(Series::sine, angle.remainder);
    auto c = refine<Ops>(Series::cosine, angle.remainder);
    if (angle.quadrant & 1) {
        std::swap(s, c);
        c = negate(c);
    }
    if (angle.quadrant & 2) {
        s = negate(s);
        c = negate(c);
    }
    if (negative) s = negate(s);
    return {s, c};
}

template <class Ops> RADIX_KERNEL_INLINE Parts<double> phases(Pair r) noexcept {
    const double code = r.hi * (math::two_over_pi * 256.) + math::rounding_bias;
    const auto i = std::bit_cast<std::uint64_t>(code);
    const auto [s, c] = backend::tables::rotations[i & 511];
    const auto apply = [i](Pair v) {
        return Pair{toggle_sign(v.hi, 0., i >> 9), toggle_sign(v.lo, 0., i >> 9)};
    };
    return circular<Ops>(r, code - math::rounding_bias, apply(s), apply(c));
}

template <ComplexOp K, class Ops> RADIX_KERNEL_INLINE Scale<double> factors(double x) noexcept {
    if constexpr (exponential_rotation<K>) {
        const double code = x * exp_steps<K> + math::rounding_bias;
        const double n = code - math::rounding_bias;
        const auto i = std::bit_cast<std::uint64_t>(code) & 31;
        return amplitude<K, Ops>(x, n, backend::tables::exp_hi[i], backend::tables::exp_lo[i],
                                 binary_scale(static_cast<int>(n) >> 5));
    } else {
        const double a = std::abs(x);
        if (a > 8.) {
            const auto f = factors<ComplexOp::exp, Ops>(a).first;
            const auto inv = math::quotient<Ops>(Pair{1., 0.}, f);
            const auto h = refinement::add(f, inv);
            const auto s = refinement::add(f, negate(inv));
            const double half = copy_sign<Ops>(.5, x);
            return {{s.hi * half, s.lo * half}, {h.hi * .5, h.lo * .5}};
        }
        const double code = a * 32. + math::rounding_bias;
        const auto i = std::bit_cast<std::uint64_t>(code) & 511;
        const auto r = a - (code - math::rounding_bias) * (1. / 32);
        const auto* p = backend::tables::sinh_cosh_grid + 4 * i;
        const Pair s{p[0], p[2]}, c{p[1], p[3]};
        const auto sh = math::shifted_hyperbolic<Ops>(r, s, c);
        return {{toggle_sign(sh.hi, x, 0), toggle_sign(sh.lo, x, 0)}, math::shifted_hyperbolic<Ops>(r, c, s)};
    }
}

template <ComplexOp K, class Ops> RotationResult scalar(Complex<double> z) noexcept {
    const double x = imaginary_phase<K> ? z.real() : z.imag();
    const double y = imaginary_phase<K> ? z.imag() : z.real();
    const double a = std::abs(y), b = std::abs(x);
    if (!(a > 0. && radix::detail::is_finite(a) && b <= (K == ComplexOp::exp2 ? 2200. : 1500.) &&
          (exponential_rotation<K> || b > 0.)))
        return exceptional<K>(z);
    if (a < 0x1p-180 || a > 4096. || b > max_scale<K> || (!exponential_rotation<K> && b < 0x1p-180))
        return refine_products<K>(y, x);
    if constexpr (K == ComplexOp::expm1) {
        if (std::max(a, b) <= rotation::short_limit) {
            double out[2];
            bool retry = false;
            small_expm1<Ops>(x, y, b, out, [&](double l, double h) { retry |= l != h; });
            if (retry) return refine_products<K>(y, x);
            return {{out[0], out[1]}, {}};
        }
    }
    const auto r = argument<K, Ops>(y);
    const auto phase = phases<Ops>(r);
    if (std::min(std::abs(phase.sine.hi), std::abs(phase.cosine.hi)) < 0x1p-14 && a > 1.)
        return refine_products<K>(y, x);
    double v[4]{};
    bool retry = false;
    products<K, Ops>(phase, factors<K, Ops>(x), v, [&](double l, double h) { retry |= l != h; });
    if (retry) return refine_products<K>(y, x);
    return {{v[0], v[1]}, {v[2], v[3]}};
}

} // namespace radix::elementary::detail::rotation
