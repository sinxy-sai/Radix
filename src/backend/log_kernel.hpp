#pragma once

#include "exp_kernel.hpp"
#include <cstdint>

namespace radix::backend::math {

// log(x) = base + extra + log1p(r), |r| <= 3/512.
// See accuracy/bounds.py for the cell bounds and FastTwoSum conditions.
// Keep their residuals for log1p, base conversion and large exponents in pow.
template<class Ops, bool NearOne = false, class V>
RADIX_KERNEL_INLINE Split<V> log_reduced(const V& r, const V& base, const V& extra) noexcept {
    const V z = r * r;
    const V zl = Ops::residual(r, r, z);
    const V tail = polynomial<Ops>(tables::log_tail, r);
    if constexpr (NearOne) {
        // Both table terms are exactly zero.
        const auto b = fast_sum(r, z * -0.5);
        return fast_sum(b.hi, b.lo + Ops::madd(r * z, tail, zl * -0.5));
    } else {
        // Except at the two centers representing 1 (base = 0), |base| > |r|.
        const auto a = fast_sum(base, r);
        const auto b = fast_sum(a.hi, z * -0.5);
        const V low = Ops::madd(r * z, tail, extra - zl * 0.5);
        return fast_sum(b.hi, (b.lo + a.lo) + low);
    }
}

// In pow, y amplifies the error in the low word of log(x). Keep the
// cubic term in two words even when the final exponent is in range.
template<class Ops, class V>
RADIX_KERNEL_INLINE Split<V> power_log(const V& r, const V& base, const V& extra) noexcept {
    const V z = r * r, zl = Ops::residual(r, r, z);
    const V cube = r * z;
    const V cube_low = Ops::madd(r, zl, Ops::residual(r, z, cube));
    const auto a = fast_sum(base, r);
    const auto b = fast_sum(a.hi, z * -0.5);
    const auto c = add_product<Ops>(b.hi, cube, V{1. / 3});
    // 1/3 split into high and low parts, followed by r^4 through r^11.
    const V third = Ops::madd(cube, V{0x1.5555555555555p-56}, cube_low * (1. / 3));
    constexpr double higher[]{-1. / 4, 1. / 5, -1. / 6, 1. / 7, -1. / 8, 1. / 9, -1. / 10, 1. / 11};
    const V rest = Ops::madd(z * z, polynomial<Ops>(higher, r), extra);
    return fast_sum(c.hi, (a.lo + b.lo + c.lo) + (third - zl * 0.5 + rest));
}

// Index directly by the leading eight fraction bits. For packed values
// in [128,256], clearing the low 45 bits recovers the integer j.
inline constexpr unsigned log_shift = 52 - 8;
inline constexpr std::uint64_t log_mask = (std::uint64_t{1} << 45) - 1;
inline constexpr std::uint64_t scaled_one = std::uint64_t{1023 - 8} << 52;

template<class Ops, bool Power, class V>
RADIX_KERNEL_INLINE Split<V> log_kernel(const V& k, const V& scaled, const V& j,
                                       const V& head, const V& tail) noexcept {
    // scaled = m/256, j approximates 256/m. The residual lies on a 2^-60 grid
    // below 2^-7 in magnitude. A fused subtraction is exact. Without
    // FMA both partial products are exact after splitting m.
    V r;
    if constexpr (Ops::fused) {
        r = Ops::madd(scaled, j, V{-1.});
    } else {
        const V h = leading(scaled);
        r = (h * j - 1.) + (scaled - h) * j;
    }
    const V base = k * tables::ln2_hi + head;  // exact multiples of 2^-36
    const V extra = Ops::madd(k, V{tables::ln2_lo}, tail);
    if constexpr (Power) return power_log<Ops>(r, base, extra);
    else return log_reduced<Ops>(r, base, extra);
}

// Only the high word of a change of base is needed.
template<Op Kernel, class Ops, class V>
RADIX_KERNEL_INLINE V log_result(const Split<V>& l) noexcept {
    if constexpr (Kernel == Op::log) {
        return l.hi;
    } else {
        static_assert(Kernel == Op::log2 || Kernel == Op::log10);
        constexpr bool two = Kernel == Op::log2;
        const V hi{two ? exp_constants::inv_ln2 : 0x1.bcb7b1526e50ep-2};
        const V lo{two ? 0x1.777d0ffda0d24p-56 : 0x1.95355baaafad3p-57};
        if constexpr (Ops::fused) {
            // Fold the low words into the final, once-rounded product.
            return Ops::madd(l.hi, hi, Ops::madd(l.hi, lo, l.lo * hi));
        } else {
            const V p = l.hi * hi;
            return p + ((l.lo * hi + l.hi * lo) + Ops::residual(l.hi, hi, p));
        }
    }
}

template<class Ops, class V>
RADIX_KERNEL_INLINE Split<V> log_times(const Split<V>& l, const V& y) noexcept {
    const V p = l.hi * y;
    return {p, Ops::madd(l.lo, y, Ops::residual(l.hi, y, p))};
}

// Reduce the two-word product without first rounding it to one double.
// Keep the low word through exp reconstruction for gradual underflow.
template<class Ops, class V>
RADIX_KERNEL_INLINE Split<V> pow_kernel(const Split<V>& p, const V& n,
                                        const V& head, const V& tail) noexcept {
    const auto r = sum(p.hi - n * (tables::ln2_hi / 32),
                       Ops::madd(n, V{-tables::ln2_lo / 32}, p.lo));
    return exp_reconstruct<Op::exp, Ops>(r, head, tail, V{0.});
}

}  // namespace radix::backend::math
