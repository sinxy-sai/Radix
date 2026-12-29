#pragma once

#include "angle.hpp"
#include "elementary/kernels/single/scalar.hpp"
#include "elementary/kernels/complex_inverse.hpp"

namespace radix::elementary::detail::inverse_complex {

template <class Ops> struct Scalar : Ops {
    static double narrow_tiny(double a, double x) noexcept {
        return a < 0x1p-126 && std::abs(x) == 1. ? a * 0x1.fffffffffffffp-1 : a;
    }
    static bool regular(double x, double y) noexcept { return y >= min_ordinate || x >= outer_axis; }
    static double root(double x) noexcept { return std::sqrt(x); }
    static bool negative(double x) noexcept { return x < 0.; }
    static Pair choose(bool yes, Pair a, Pair b) noexcept { return yes ? a : b; }
    static double with_sign(double a, double x) noexcept { return copy_sign<Ops>(a, x); }
};

template <Op K, ComplexScalar T> RADIX_COLD T exceptional(T z) noexcept;

template <Op K, class Ops> RADIX_KERNEL_INLINE double log_increment(Pair t, double x, double y) noexcept {
    const auto s = math::sum(t.hi, 1.);
    const Pair a{s.hi, s.lo + t.lo};
    const bool tiny = t.hi <= 0x1p-8;
    if constexpr (Ops::fused) {
        if (!tiny) {
            const auto bounds = polar_log_bounds<Op::log, Ops>(a);
            if (same_rounding(bounds)) return bounds.lower;
        }
    }
    const auto l = tiny ? math::log_reduced<Ops, true>(t.hi, 0., 0.) : log_positive<Ops>(a.hi);
    const Pair v = math::fast_sum(l.hi, l.lo + (tiny ? t.lo : a.lo) / a.hi);
    if (within_limit(v, math::log_limit)) return v.hi;
    if (tiny) {
        const auto w = math::multiply<Ops>(t, refinement::evaluate<Ops>(t, backend::tables::log_extended));
        if constexpr (arctangent<K>)
            if (!within_limit(w, math::refined_limit)) return 4. * exact_atan_imag(x, y);
        return w.hi;
    }
    return refinement::add(refinement::logarithm<Ops>(a.hi), {a.lo / a.hi, 0.}).hi;
}

template <Op K, class Ops, ComplexScalar T> RADIX_KERNEL_INLINE T scalar(T z) noexcept {
    using R = typename T::value_type;
    const double re = z.real(), im = z.imag();
    const double sx = swap_axes<K> ? im : re;
    const double x = std::abs(sx), y = std::abs(swap_axes<K> ? re : im);
    if (!(x >= minimum && x <= maximum && y >= minimum && y <= maximum)) return exceptional<K>(z);
    if constexpr (std::same_as<R, float>) {
        using S = math::FloatScalar<Ops>;
        const auto [angle, log] = widened<K, S>(x, y, sx);
        const auto stable = [](double a) {
            return float(a * (1. - single_guard)) == float(a * (1. + single_guard));
        };
        if (stable(angle) && stable(log)) {
            const auto [r, i] = apply_signs<K, S>(re, im, angle, log);
            return {R(r), R(i)};
        }
    }
    const auto [u, v, w] = reduce<K, Scalar<Ops>>(x, y, sx);
    const bool neg = v.hi < 0.;
    const auto b = std::abs(v.hi);
    const bool swap = u.hi > b;
    Pair n, d;
    if constexpr (Ops::fused) {
        const double low = Ops::select(neg, -v.lo, v.lo);
        n = {Ops::minimum(b, u.hi), Ops::select(swap, low, u.lo)};
        d = {Ops::maximum(b, u.hi), Ops::select(swap, u.lo, low)};
    } else {
        const auto a = neg ? negate(v) : v;
        n = swap ? a : u;
        d = swap ? u : a;
    }
    const auto theta = positive_angle<Op::log, Ops>(n, d, swap, neg);
    const auto [r, i] =
        components<K, Scalar<Ops>, std::same_as<R, float>>(re, im, theta, log_increment<K, Ops>(w, x, y));
    return {R(r), R(i)};
}

} // namespace radix::elementary::detail::inverse_complex
