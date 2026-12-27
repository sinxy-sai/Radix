#pragma once

#include "elementary/kernels/trig_kernel.hpp"
#include "hyperbolic.hpp"
#include "core/backend/operations.hpp"
#include <bit>
#include <limits>
#include <span>

namespace radix::backend::math {

template <Op K>
inline constexpr bool circle_family =
    K == Op::sin || K == Op::cos || K == Op::tan || K == Op::sinpi || K == Op::cospi;

inline constexpr double vector_circle_guard = 0x1p-44;
inline constexpr double vector_turn_guard = 0x1p-42;
inline constexpr double vector_tangent_guard = 0x1p-42;
inline constexpr double vector_circle_limit = 0x1p20;

template <class Ops, class V> RADIX_KERNEL_INLINE V float_sine(V r) noexcept {
    constexpr double terms[]{1.,
                             -1. / 6,
                             1. / 120,
                             -1. / 5040,
                             1. / 362880,
                             -1. / 39916800,
                             1. / 6227020800.,
                             -1. / 1307674368000.,
                             1. / 355687428096000.,
                             -1. / 121645100408832000.};
    return r * polynomial<Ops>(terms, r * r);
}

template <class Ops, class V> RADIX_KERNEL_INLINE V float_cosine(V r) noexcept {
    constexpr double terms[]{1.,
                             -.5,
                             1. / 24,
                             -1. / 720,
                             1. / 40320,
                             -1. / 3628800,
                             1. / 479001600,
                             -1. / 87178291200.,
                             1. / 20922789888000.,
                             -1. / 6402373705728000.};
    return polynomial<Ops>(terms, r * r);
}

template <class Ops> struct FloatReduction {
    using V = typename Ops::Vector;
    V r, code;
    typename Ops::Mask valid;

    explicit FloatReduction(V x) noexcept : r(0.), code(0.), valid(Ops::bounded(x, vector_circle_limit)) {
        const V a = Ops::choose(valid, x, V{0.});
        const V bias{rounding_bias};
        code = Ops::madd(a, V{two_over_pi * .5}, bias);
        const V n = code - bias;
        if constexpr (Ops::fused) {
            const V t = Ops::madd(n, V{-2. * half_pi}, a);
            r = Ops::madd(n, V{-2. * half_pi_low}, t);
        } else {
            // Exact products of the split leading terms avoid a large
            // absolute reduction error in the absence of fused operations.
            r = subtract_quadrants(a, n + n).hi;
        }
    }

    template <bool Cos> RADIX_KERNEL_INLINE unsigned store(float* out) const noexcept {
        const V v = Ops::parity(Cos ? float_cosine<Ops>(r) : float_sine<Ops>(r), code);
        const V g{vector_circle_guard};
        return Ops::interval(v - g, v + g, valid, out);
    }

    RADIX_KERNEL_INLINE unsigned tangent(float* out) const noexcept {
        constexpr double scale = tangent_fraction::denominator[0];
        const V z = V{0.} - r * r;
        const V d = polynomial<Ops>(tangent_fraction::denominator, z);
        const auto regular = Ops::both(valid, Ops::less(V{0x1p-20 * scale}, Ops::abs(d)));
        const V inv = V{1.} / Ops::choose(regular, d, V{scale});
        const V v = (r * polynomial<Ops>(tangent_fraction::numerator, z)) * inv;
        const V g = (Ops::abs(inv) * (vector_tangent_guard * scale)) * (V{1.} + Ops::abs(v));
        return Ops::interval(v - g, v + g, regular, out);
    }
};

// All binary32 numbers from 2^24 on are even integers. The signed
// distance to the nearest integer is exact. cospi uses a cofunction so
// half-integer zeros are exact too, even next to the largest half turn.
template <Op K, class Ops, class V> RADIX_KERNEL_INLINE unsigned float_turn(V x, float* out) noexcept {
    constexpr bool cosine = K == Op::cospi;
    const auto finite = Ops::bounded(x, std::numeric_limits<float>::max());
    const V a = Ops::choose(Ops::bounded(x, 0x1p24), x, V{0.});
    const V bias{rounding_bias};
    const V code = a + bias;
    const V t = a - (code - bias);
    const V d = cosine ? V{.5} - Ops::abs(t) : t;
    const V v = Ops::parity(float_sine<Ops>(d * (2. * half_pi)), code);
    const V zero = cosine ? V{0.} : Ops::with_sign(V{0.}, x);
    return Ops::store(Ops::choose(Ops::equal_zero(d), zero, v), vector_turn_guard, finite, out);
}

template <class Ops>
std::size_t float_sincos(VectorView<float> x, std::span<float> sine, std::span<float> cosine,
                         Unary<float> sin_fn, Unary<float> cos_fn) noexcept {
    const auto end = x.size() / Ops::width * Ops::width;
    for (std::size_t i = 0; i < end; i += Ops::width) {
        const FloatReduction<Ops> step(Ops::template load<false>(x, i));
        const auto repair = [&](unsigned mask, float* out, Unary<float> fn) {
            while (mask) {
                const auto j = i + std::countr_zero(mask);
                out[j] = fn(x[j]);
                mask &= mask - 1;
            }
        };
        const auto s = step.template store<false>(sine.data() + i);
        const auto c = step.template store<true>(cosine.data() + i);
        repair(s, sine.data(), sin_fn);
        repair(c, cosine.data(), cos_fn);
    }
    return end;
}

} // namespace radix::backend::math
