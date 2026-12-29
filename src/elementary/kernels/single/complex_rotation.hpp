#pragma once

#include "circle.hpp"
#include "power.hpp"
#include "scalar.hpp"
#include "elementary/kernels/complex_rotation.hpp"

namespace radix::elementary::detail::rotation {

// The circle reduction, exp grid and interval check are shared with
// the real binary32 kernels. Keep both factors in binary64 until the
// final product. Near an axis the small sine has relative accuracy on
// the central cell only. Retry other close approaches in two words.
template <ComplexOp K, class S, class V>
RADIX_KERNEL_INLINE unsigned single_values(V re, V im, V* out) noexcept {
    const V x = imaginary_phase<K> ? re : im;
    const V y = imaginary_phase<K> ? im : re;
    const auto bound = S::bounded(x, math::float_exp_limit);
    const auto phase = argument<K, S>(y);
    const math::FloatReduction<S> reduction(phase.hi);
    const V r = reduction.r + S::choose(reduction.valid, phase.lo, V{0.});
    const auto ok = S::both(bound, reduction.valid);
    const V a = S::choose(bound, x, V{0.});
    const V s = S::choose(S::equal_zero(y), y, S::parity(math::float_sine<S>(r), reduction.code));
    const V c = S::parity(math::float_cosine<S>(r), reduction.code);
    const auto safe = S::maximum(V{1.} - S::abs(y), S::minimum(S::abs(c), S::abs(s)));
    const auto valid = S::both(ok, S::less(V{0x1p-10}, safe));

    if constexpr (exponential_rotation<K>) {
        constexpr auto op = K == ComplexOp::exp2 ? Op::exp2 : Op::exp;
        const auto f = math::float_exponential<op, S>(a, S::factor);
        if constexpr (K == ComplexOp::expm1)
            out[0] = S::madd(c, f, V{-1.});
        else
            out[0] = c * f;
        out[1] = s * f;
    } else {
        V sh, ch;
        if (S::all(S::bounded(a, 2.))) {
            sh = math::float_hyperbolic<Op::sinh, S>(a);
            ch = math::float_hyperbolic<Op::cosh, S>(a);
        } else {
            // expm1(|x|) and 1-exp(-|x|) agree to first order at zero.
            const auto f = math::float_exponential<Op::expm1, S>(S::abs(a), S::factor);
            const auto g = f / (V{1.} + f);
            sh = S::with_sign((f + g) * .5, a);
            ch = S::madd(.5 * f, g, V{1.});
        }
        if constexpr (tangent<K>) {
            const auto inv = V{1.} / S::madd(sh, sh, c * c);
            constexpr auto circular = K == ComplexOp::tan ? 0 : 1;
            out[circular] = s * c * inv;
            out[1 - circular] = sh * ch * inv;
        } else if constexpr (K == ComplexOp::sinh) {
            out[0] = c * sh;
            out[1] = s * ch;
        } else if constexpr (K == ComplexOp::cosh) {
            out[0] = c * ch;
            out[1] = s * sh;
        } else {
            if constexpr (K != ComplexOp::cos) {
                out[0] = s * ch;
                out[1] = c * sh;
            }
            if constexpr (K != ComplexOp::sin) {
                constexpr auto offset = K == ComplexOp::sincos ? 2 : 0;
                out[offset] = c * ch;
                out[offset + 1] = (s * (-1.)) * sh;
            }
        }
    }

    // The angular series has an absolute error bound. Beyond the central
    // cell, the lower bound above turns it into a relative one. Allow
    // for both products and the quotient. For expm1 keep an absolute
    // term so the test also covers cancellation in the subtraction.
    constexpr double guard = 0x1p-33;
    unsigned mask;
    if constexpr (K == ComplexOp::expm1) {
        const V radius = (V{1.} + S::abs(out[0])) * guard;
        mask = S::uncertain(out[0] - radius, out[0] + radius, valid);
    } else
        mask = S::uncertain(out[0] * (1. - guard), out[0] * (1. + guard), valid);
    constexpr unsigned count = K == ComplexOp::sincos ? 4 : 2;
    for (unsigned i = 1; i < count; ++i) mask |= S::uncertain(out[i] * (1. - guard), out[i] * (1. + guard));
    return mask;
}

template <ComplexOp K> RADIX_COLD SingleRotation retry_single(Complex<float> z) noexcept;

template <ComplexOp K, class Ops> SingleRotation single(Complex<float> z) noexcept {
    double v[4]{};
    if (single_values<K, math::FloatScalar<Ops>>(double(z.real()), double(z.imag()), v))
        return retry_single<K>(z);
    return {{float(v[0]), float(v[1])}, {float(v[2]), float(v[3])}};
}

#ifdef RADIX_HAS_FMA
template <ComplexOp K> SingleRotation fused(Complex<float> z) noexcept;
#endif
} // namespace radix::elementary::detail::rotation
