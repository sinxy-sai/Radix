#pragma once

#include "elementary/kernels/exp_coefficients.hpp"
#include "elementary/kernels/polynomial.hpp"
#include "core/backend/operations.hpp"
#include "core/backend/tables/fused_tables.hpp"
#include <array>

namespace radix::backend::math {

// One 64-byte row is enough for all 8 residues of the exponent.
// The table values are the binary64 heads from the checked 512-cell grid.
alignas(64) inline constexpr auto eighths = [] {
    std::array<double, 8> values{};
    for (unsigned i = 0; i < 8; ++i) values[i] = grid::powers[i * 64];
    return values;
}();

inline constexpr double float_exp_bias = 0x1.8p49;
inline constexpr double float_exp_limit = 150.;
inline constexpr double float_exp_guard = 0x1p-41;
inline constexpr double float_exp_ln2 = 0x1.62e42fefa39efp-1;

template <Op K> inline constexpr bool exp_family = K == Op::exp || K == Op::exp2 || K == Op::expm1;

// Reduce to |r| < .044. The encoded eighth-integer supplies both
// floor(k) and the residue, including on the negative half of the grid.
template <Op K, class Ops, class V, class Scale>
RADIX_KERNEL_INLINE V float_exponential(V x, Scale scale) noexcept {
    static_assert(exp_family<K>);
    const V bias{float_exp_bias};
    const V code = K == Op::exp2 ? x + bias : Ops::madd(x, V{exp_constants::inv_ln2}, bias);
    const V k = code - bias;
    const V factor = scale(code, k);
    const V r = K == Op::exp2 ? (x - k) * V{float_exp_ln2} : Ops::madd(k, V{-float_exp_ln2}, x);
    constexpr double tail[]{.5, 1. / 6, 1. / 24, 1. / 120, 1. / 720, 1. / 5040};
    const V delta = Ops::madd(r * r, polynomial<Ops>(tail, r), r);
    // expm1 must keep delta separate until after subtracting one. For
    // k == 0 this also preserves the leading term of tiny arguments.
    return Ops::madd(factor, delta, K == Op::expm1 ? factor - V{1.} : factor);
}

// Widened binary32 logarithm on the 1024-cell grid. A degree-five
// series suffices on |r| <= 0.0012 and for the direct interval 1/256.
template<class Ops, class V>
RADIX_KERNEL_INLINE V float_log_value(V r, V base, V tail) noexcept {
    const V r2 = r*r;
    const V a = Ops::madd(r, V{1./3}, V{-1./2});
    const V b = Ops::madd(r, V{1./5}, V{-1./4});
    return (base + r) + Ops::madd(r2, Ops::madd(r2, b, a), tail);
}

template <Op K>
inline constexpr bool log_family = K == Op::log || K == Op::log1p || K == Op::log2 || K == Op::log10;

inline constexpr double vector_log_guard = 0x1p-43;
inline constexpr double vector_pow_guard = 0x1p-36;
inline constexpr double log10_e = 0x1.bcb7b1526e50ep-2;
inline constexpr double log10_2 = 0x1.34413509f79ffp-2;

// x = (1 + d) * 2^e with 3/4 <= 1+d < 3/2. The atanh argument
// d/(2+d) stays in [-1/7, 1/5). No cancellation occurs around x = 1.
template <Op K, class Ops, class V> RADIX_KERNEL_INLINE V float_logarithm(V x, V arg) noexcept {
    static_assert(log_family<K> || K == Op::pow);
    constexpr bool two = K == Op::log2 || K == Op::pow;
    constexpr double step = two ? 1. : K == Op::log10 ? log10_2 : float_exp_ln2;
    constexpr double scale = 2 * (two ? exp_constants::inv_ln2 : K == Op::log10 ? log10_e : 1.);
    constexpr double terms[]{scale,      scale / 3,  scale / 5,  scale / 7,  scale / 9,
                             scale / 11, scale / 13, scale / 15, scale / 17, scale / 19};
    const auto [m, e] = Ops::normalize(arg);
    V d = m - V{1.};
    // In the central binade log1p must use the original x. Forming
    // (1+x)-1 would discard the smallest inputs, including subnormals.
    if constexpr (K == Op::log1p) d = Ops::choose(Ops::equal_zero(e), x, d);
    const V r = d / (V{2.} + d);
    const V small = r * polynomial<Ops>(terms, r * r);
    return Ops::madd(e, V{step}, small);
}

template <Op K, class Ops, class V> RADIX_KERNEL_INLINE unsigned float_power(V x, V y, float* out) noexcept {
    if constexpr (exp_family<K>) {
        const auto valid = Ops::bounded(x, float_exp_limit);
        const V a = Ops::choose(valid, x, V{0.});
        auto v = float_exponential<K, Ops>(a, Ops::factor);
        if constexpr (K == Op::expm1) v = Ops::with_sign(v, x);
        return Ops::store(v, float_exp_guard, valid, out);
    } else {
        const V arg = K == Op::log1p ? x + V{1.} : x;
        const auto valid = Ops::positive(arg);
        const V a = Ops::choose(valid, arg, V{1.});
        const V direct = K == Op::log1p ? Ops::choose(valid, x, V{0.}) : a;
        auto v = Ops::template logarithm<K>(direct, a);
        if constexpr (K == Op::pow) {
            const V exponent = v * y;
            const auto interior = Ops::both(valid, Ops::bounded(exponent, float_exp_limit));
            const V p = Ops::choose(interior, exponent, V{0.});
            v = float_exponential<Op::exp2, Ops>(p, Ops::factor);
            return Ops::store(v, vector_pow_guard, interior, out);
        } else {
            if constexpr (K == Op::log1p) v = Ops::with_sign(v, x);
            return Ops::store(v, vector_log_guard, valid, out);
        }
    }
}

} // namespace radix::backend::math
