#pragma once

#include "exp_kernel.hpp"

namespace radix::backend::math {

// log(x) = base + extra + log1p(r + delta), |r| <= 1/128.
// The first two terms dominate the polynomial, especially near x = 1.
// Keep their residuals for log1p, base conversion and large exponents in pow.
template<class Ops, bool NearOne = false, class V>
RADIX_KERNEL_INLINE Split<V> log_reduced(const V& r, const V& delta,
                                         const V& base, const V& extra) noexcept {
    const V z = r * r;
    const V zl = Ops::residual(r, r, z);
    const V tail = polynomial<Ops>(tables::log_tail, r);
    if constexpr (NearOne) {
        // base, extra and the division residual are all exactly zero.
        const auto b = fast_sum(r, z * -0.5);
        return fast_sum(b.hi, b.lo + Ops::madd(r * z, tail, zl * -0.5));
    } else {
        const V derivative = (V{1.} - r) * (V{1.} + z);
        const V correction = Ops::madd(delta, derivative, zl * -0.5);
        // Except at the two centers representing 1 (base = 0), |base| > |r|.
        const auto a = fast_sum(base, r);
        const auto b = fast_sum(a.hi, z * -0.5);
        const V low = Ops::madd(r * z, tail, correction + extra);
        return fast_sum(b.hi, (b.lo + a.lo) + low);
    }
}

// The product y*log(x) can approach an overflow or underflow threshold
// with |y| very large. Carry the cubic term in two words on that path.
template<class Ops>
inline Split<double> boundary_log(double r, double delta, double base, double extra) noexcept {
    const double z = r * r, zl = Ops::residual(r, r, z);
    const double cube = r * z;
    const double cube_low = Ops::madd(r, zl, Ops::residual(r, z, cube));
    const auto a = fast_sum(base, r);
    const auto b = fast_sum(a.hi, z * -0.5);
    const auto c = add_product<Ops>(b.hi, cube, 1. / 3);
    // 1/3 split into high and low parts, followed by r^4 through r^11.
    const double third = Ops::madd(cube, 0x1.5555555555555p-56, cube_low * (1. / 3));
    constexpr double higher[]{-1. / 4, 1. / 5, -1. / 6, 1. / 7, -1. / 8, 1. / 9, -1. / 10, 1. / 11};
    const double rest = Ops::madd(z * z, polynomial<Ops>(higher, r), extra);
    const double correction = Ops::madd(delta, (1. - r) * (1. + z) * (1. + z * z), zl * -0.5);
    return fast_sum(c.hi, (a.lo + b.lo + c.lo) + (correction + third + rest));
}

// Round m to c = 1 + i/64. Subtraction m-c is exact. With FMA,
// the quotient residual needs only a fused subtraction and a multiply.
template<class Ops, bool Boundary = false, class V>
RADIX_KERNEL_INLINE Split<V> log_kernel(const V& k, const V& m, const V& c, const V& inverse,
                                       const V& head, const V& tail) noexcept {
    const V d = m - c;
    const V r = d * inverse;
    V delta;
    if constexpr (Ops::fused) {
        delta = Ops::difference(d, r, c) * inverse;
    } else {
        // c has at most 7 bits, so splitting just r suffices.
        const V h = leading(r);
        delta = ((d - h * c) - (r - h) * c) * inverse;
    }
    const V base = k * tables::log_hi[64] + head;  // exact multiples of 2^-36
    const V extra = Ops::madd(k, V{tables::log_lo[64]}, tail);
    if constexpr (Boundary) return boundary_log<Ops>(r, delta, base, extra);
    else return log_reduced<Ops>(r, delta, base, extra);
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
        const V p = l.hi * hi;
        return p + Ops::madd(l.lo, hi, Ops::madd(l.hi, lo, Ops::residual(l.hi, hi, p)));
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
    const auto r = sum(p.hi - n * (tables::log_hi[64] / 32),
                       Ops::madd(n, V{-tables::log_lo[64] / 32}, p.lo));
    return exp_reconstruct<Op::exp, Ops>(r, head, tail, V{0.});
}

}  // namespace radix::backend::math
