#pragma once

#include "complex_rotation.hpp"
#include "complex_log.hpp"
#include "single/angles.hpp"
#include "single/circle.hpp"
#include "single/power.hpp"

namespace radix::elementary::detail::complex_power {
using backend::Op;
namespace math = backend::math;
using math::Split;

template <class V> struct Exponent {
    Split<V> scale, phase;
};

// Hold both components of w log(z) until the exponential and circular
// reductions. Independent rounding of the angle and radius loses the
// small component near a quadrant boundary.
template <class Ops, class V>
RADIX_KERNEL_INLINE Exponent<V> exponent(Split<V> radius, Split<V> angle, V a, V b) noexcept {
    const auto product = [](Split<V> u, V v, Split<V> x, V y) {
        const auto p = math::log_times<Ops>(u, v);
        const auto q = math::log_times<Ops>(x, y);
        const auto sum = math::sum(p.hi, q.hi);
        return math::sum(sum.hi, sum.lo + (p.lo + q.lo));
    };
    return {product(radius, a, angle, V{0.} - b), product(angle, a, radius, b)};
}

template <class Ops, class V>
RADIX_KERNEL_INLINE Exponent<V> reduce(Split<V> norm, Split<V> log, Split<V> angle, V a, V b) noexcept {
    const auto r = radius_result<Op::log, Ops>(norm, log);
    return exponent<Ops>(Split<V>{r.hi * .5, r.lo * .5}, angle, a, b);
}

// Both powers and products stay in binary64 until the final two
// interval checks. Include absolute errors from the logarithm and the
// angle even if one of the two linear combinations nearly vanishes.
template <class S, class V>
RADIX_KERNEL_INLINE std::pair<V, V> widened(V x, V y, V a, V b, unsigned& mask) noexcept {
    const V norm = S::madd(x, x, y * y);
    const V l = .5 * math::float_logarithm<Op::log, S>(norm, norm);
    const V angle = math::float_phase<S>(x, y);
    const V u = S::madd(a, l, V{0.} - b * angle), v = S::madd(a, angle, b * l);
    const auto ok = S::bounded(u, math::float_exp_limit);
    const V f = math::float_exponential<Op::exp, S>(S::choose(ok, u, V{0.}), S::factor);
    const math::FloatReduction<S> r(v);
    const V scale = (V{1.} + S::abs(a) + S::abs(b)) * (V{1.} + S::abs(l));
    const V radius = (scale * 0x1p-40) * f;
    const auto finish = [&](V value) {
        const V part = S::parity(value, r.code) * f;
        mask |= S::uncertain(part - radius, part + radius, ok);
        return part;
    };
    return {finish(math::float_cosine<S>(r.r)), finish(math::float_sine<S>(r.r))};
}

// Scale the absolute phase error by the amplitude, even when one
// component vanishes. A relative test alone cannot detect cancellation.
template <class Ops, class V, class Check>
RADIX_KERNEL_INLINE std::pair<V, V> products(Exponent<V> e, rotation::Parts<V> phase, Split<V> f, V weight,
                                             Check check) noexcept {
    f.lo = Ops::madd(f.hi, e.scale.lo, f.lo);
    const V radius = (weight * 0x1p-64) * f.hi;
    const auto finish = [&](Split<V> p) {
        const auto a = math::raw_product<Ops>(p, f);
        const auto lo = a.hi + (a.lo - radius);
        check(lo, a.hi + (a.lo + radius));
        return lo;
    };
    return {finish(phase.cosine), finish(phase.sine)};
}

inline constexpr double minimum = 0x1p-450, maximum = 0x1p450;
inline constexpr double bound = 32., phase_limit = 4096., scale_limit = 560.;

template <ComplexScalar T> RADIX_COLD T refined(T z, T w) noexcept;
#ifdef RADIX_HAS_FMA
template <ComplexScalar T> T fused(T z, T w) noexcept;
template <ComplexScalar T>
void batch(VectorView<T> x, VectorView<T> y, T* out, std::size_t start, std::size_t size) noexcept;
#endif
} // namespace radix::elementary::detail::complex_power
