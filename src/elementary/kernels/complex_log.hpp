#pragma once

#include "elementary/scalar/log.hpp"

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

template <backend::Op K, class Ops> double log_radius(double x, double y) noexcept {
    const auto s = square_radius<K == backend::Op::log1p, Ops>(x, y);
    if (s.hi >= 0x1p-990 && s.hi <= 0x1p990 && std::abs(s.hi - 1.) > radius_limit) {
        const auto p = radius_result<K, Ops>(s, log_positive<Ops>(s.hi));
        if (backend::math::within_limit(p, backend::math::log_limit)) return .5 * p.hi;
    }
    return unusual_radius<K>(x, y, s.hi);
}

template <backend::Op K> double log_angle(double x, double y) noexcept;

#ifdef RADIX_HAS_FMA
template <backend::Op K>
void log_angles(const double* x, const double* y, double* out, std::size_t n) noexcept;

template <backend::Op K>
void log_radii(const double* x, const double* y, double* r, std::size_t count) noexcept;
#endif

} // namespace radix::elementary::detail
