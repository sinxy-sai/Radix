#pragma once

#include "elementary/kernels/hyperbolic_grid.hpp"
#include "log.hpp"

#include <bit>
#include <cmath>

namespace radix::elementary::detail {

namespace math = backend::math;

template <backend::Op K, class Ops> RADIX_KERNEL_INLINE double short_hyperbolic(double x) noexcept {
    using backend::Op;
    const double code = x * 32. + math::rounding_bias;
    const auto n = std::bit_cast<std::uint64_t>(code) & 511;
    const double r = x - (code - math::rounding_bias) * (1. / 32);
    const double z = r * r;
    if constexpr (K == Op::tanh) {
        const double t = backend::tables::tanh_grid[2 * n];
        const double p = Ops::madd(z, Ops::madd(z, -17. / 315, 2. / 15), -1. / 3);
        const double u = Ops::madd(r * z, p, r);
        return (t + u) / Ops::madd(t, u, 1.);
    } else {
        const auto* t = backend::tables::sinh_cosh_grid + 4 * n;
        const double f = t[K == Op::cosh], g = t[K == Op::sinh];
        const double s = Ops::madd(z, Ops::madd(z, 1. / 5040, 1. / 120), 1. / 6);
        const double c = Ops::madd(z, Ops::madd(z, 1. / 720, 1. / 24), .5);
        return Ops::madd(f * z, c, f) + (r * g) * Ops::madd(z, s, 1.);
    }
}

template <backend::Op K, class Ops> RADIX_KERNEL_INLINE math::Split<double> shifted(double x) noexcept {
    const double code = x * 32. + math::rounding_bias;
    const auto n = std::bit_cast<std::uint64_t>(code) & 511;
    const double r = x - (code - math::rounding_bias) * (1. / 32);
    if constexpr (K == backend::Op::tanh) {
        const auto* t = backend::tables::tanh_grid + 2 * n;
        return math::shifted_tanh<Ops>(r, {t[0], t[1]});
    } else {
        const auto* t = backend::tables::sinh_cosh_grid + 4 * n;
        const math::Split<double> s{t[0], t[2]}, h{t[1], t[3]};
        if constexpr (K == backend::Op::sinh)
            return math::shifted_hyperbolic<Ops>(r, s, h);
        else
            return math::shifted_hyperbolic<Ops>(r, h, s);
    }
}

inline constexpr double short_hyperbolic_guard = 0x1p-44;
inline constexpr double short_inverse_guard = 0x1p-38;

template <backend::Op K, Real T, class Ops> RADIX_KERNEL_INLINE T first_hyperbolic(double x) noexcept {
    using backend::Op;
    if constexpr (std::same_as<T, float>) {
        double v;
        if constexpr (math::inverse_hyperbolic<K>) {
            if (x < 0x1p-6) return 0;
            const double u =
                K == Op::atanh ? (1 + x) / (1 - x) : x + scalar_sqrt(x * x + (K == Op::asinh ? 1. : -1.));
            if constexpr (Ops::fused) {
                const auto l = grid_log<Ops>(u).value;
                v = l.hi + l.lo;
            } else {
                v = log_positive<Ops>(u).hi;
            }
            if constexpr (K == Op::atanh) v *= 0.5;
        } else {
            if (x > 8.) return 0;
            v = short_hyperbolic<K, Ops>(x);
        }
        constexpr double guard = math::inverse_hyperbolic<K> ? short_inverse_guard : short_hyperbolic_guard;
        const auto a = static_cast<float>(v * (1. - guard)), b = static_cast<float>(v * (1. + guard));
        return a == b ? a : 0;
    } else if constexpr (math::inverse_hyperbolic<K>) {
        if constexpr (Ops::fused) {
            if (x >= 0x1p450) return 0;
            const auto u = math::hyperbolic_argument<K, Ops>(x, [](double y) { return scalar_sqrt(y); });
            const auto l = grid_log<Ops>(u.hi);
            const double c = l.value.lo + u.lo / u.hi;
            const double w = Ops::madd(l.value.hi, grid::relative_floor, l.square);
            const double radius = Ops::madd(w, 2 * grid::log_guard, math::hyperbolic_floor);
            const double lo = l.value.hi + (c - radius), hi = l.value.hi + (c + radius);
            if (lo == hi) return K == Op::atanh ? 0.5 * lo : lo;
        }
        return 0;
    } else {
        if (x <= 8.) {
            const auto v = shifted<K, Ops>(x);
            const auto b = grid::enclose<Ops>(v, v.hi, math::hyperbolic_grid_guard);
            if (b.lower == b.upper) return b.lower;
        }
        return 0;
    }
}

} // namespace radix::elementary::detail
