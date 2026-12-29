#pragma once

#include "complex_polar.hpp"

namespace radix::elementary::detail {

inline constexpr double radius_limit = 0x1p-24;

// For log1p, form (1 + x)^2 + y^2 before rounding away the increment.
// The displacement from one needs a separate path close to the unit circle.
template <bool Increment, class Ops, class V>
RADIX_KERNEL_INLINE numeric::Split<V> square_radius(V x, V y) noexcept {
    const auto a = Increment ? numeric::sum(x, V(1.)) : numeric::Split<V>{x, V(0.)};
    const auto p = a.hi * a.hi, q = y * y;
    auto z = numeric::sum(p, q);
    z.lo = z.lo + (Ops::residual(a.hi, a.hi, p) + Ops::residual(y, y, q));
    if constexpr (Increment) z.lo = Ops::madd(a.hi + a.hi, a.lo, z.lo);
    return z;
}

template <backend::Op K, class Ops, class V>
RADIX_KERNEL_INLINE numeric::Split<V> radius_result(numeric::Split<V> norm,
                                                    numeric::Split<V> logarithm) noexcept {
    constexpr auto base = K == backend::Op::log1p ? backend::Op::log : K;
    const auto value = numeric::sum(logarithm.hi, logarithm.lo + norm.lo / norm.hi);
    return backend::math::log_result<base, Ops>(value);
}

template <backend::Op K> double unusual_radius(double x, double y, double norm) noexcept;

template <backend::Op K, class Ops> RADIX_KERNEL_INLINE double log_radius(double x, double y) noexcept {
    const auto s = square_radius<K == backend::Op::log1p, Ops>(x, y);
    if (s.hi >= 0x1p-990 && s.hi <= 0x1p990 && std::abs(s.hi - 1.) > radius_limit) {
        if constexpr (Ops::fused) {
            const auto bounds = polar_log_bounds<K, Ops>(s);
            if (same_rounding(bounds)) return .5 * bounds.lower;
        } else {
            const auto p = radius_result<K, Ops>(s, log_positive<Ops>(s.hi));
            if (backend::math::within_limit(p, backend::math::log_limit)) return .5 * p.hi;
        }
    }
    return unusual_radius<K>(x, y, s.hi);
}

// Widened binary32 components have normal squares in binary64. An
// absolute term in the radius bound also covers cancellation at |z|=1.
template <backend::Op K, class S, class V>
RADIX_KERNEL_INLINE std::pair<V, V> float_complex_log(V x, V y, unsigned& mask) noexcept {
    using backend::Op;
    namespace m = backend::math;
    constexpr auto base = K == Op::log1p ? Op::log : K;
    const V a = K == Op::log1p ? x + V{1.} : x;
    const auto ok = S::both(S::positive(S::abs(a)), S::positive(S::abs(y)));
    if constexpr (std::same_as<V, double>) {
        if (!ok) {
            mask |= 1u;
            return {};
        }
    }
    const V u = S::choose(ok, a, V{1.}), v = S::choose(ok, y, V{1.});
    const V norm = S::madd(u, u, v * v);
    const auto l = .5 * widened_log<base, S>(norm, norm);
    constexpr double factor = base == Op::log2    ? backend::exp_constants::inv_ln2
                              : base == Op::log10 ? m::log10_e
                                                  : 1.;
    const auto phase = S::with_sign(widened_angle<S>(S::abs(v), u), v) * factor;
    const V radius = (V{1.} + S::abs(l)) * 0x1p-40;
    mask |= S::uncertain(l - radius, l + radius, ok);
    mask |= S::uncertain(phase * (1. - m::float_angle_guard), phase * (1. + m::float_angle_guard));
    return {l, phase};
}

template <backend::Op K> double log_angle(double x, double y) noexcept;

#ifdef RADIX_HAS_FMA
template <backend::Op K>
void float_logs(const Complex<float>* x, Complex<float>* out, std::size_t n) noexcept;

template <backend::Op K>
void log_angles(const double* x, const double* y, double* out, std::size_t n) noexcept;

template <backend::Op K>
void log_radii(const double* x, const double* y, double* r, std::size_t count) noexcept;
#endif

} // namespace radix::elementary::detail
