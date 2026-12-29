#pragma once

#include "core/backend/compensated.hpp"
#include "core/backend/operations.hpp"
#include "exp_coefficients.hpp"
#include "core/backend/tables/log_tables.hpp"
#include "polynomial.hpp"
#include <radix/core/constants.hpp>

namespace radix::backend::math {

template<Op Kernel, class Ops, class V>
RADIX_KERNEL_INLINE Split<V> exp_reconstruct(const Split<V>& r, const V& head,
                                            const V& tail, const V& inverse_scale) noexcept {
    // |r| <= ln(2)/64. The quadratic term is much larger than the
    // remaining tail, so include it in the compensated reconstruction.
    const V a = r.hi, z = a * a;
    const V small = Ops::madd(a * z, polynomial<Ops>(tables::exp_tail, a),
                              Ops::residual(a, a, z) * 0.5);

    Split<V> base{head, 0.};
    if constexpr (Kernel == Op::expm1) base = sum(head, 0. - inverse_scale);
    // The square and its residual are independent of the linear term.
    Split<V> first;
    if constexpr (Kernel == Op::expm1) {
        // In the first nonzero cell head*a can exceed half the
        // magnitude of head-1. Do not assume exact FMA recovery there.
        const V p = head*a;
        first = sum(base.hi, p);
        first.lo = first.lo + Ops::residual(head,a,p);
    } else {
        first = add_product<Ops>(base.hi, head, a);
    }
    const auto second = add_product<Ops>(first.hi, head, z * 0.5);
    const V low = first.lo + (second.lo + base.lo);
    const V extra = Ops::madd(Ops::madd(head, r.lo, tail), (V{1.} + a) + z * 0.5, low);
    return fast_sum(second.hi, Ops::madd(head, small, extra));
}

// n = 32*k + j. Compute 2^(j/32) * exp(r), optionally minus 2^-k.
// Keep the low word through reconstruction. It decides which subnormal
// to return when scaling a rounded significand would round a second time.
template<Op Kernel, class Ops, class V>
RADIX_KERNEL_INLINE Split<V> exp_kernel(const V& x, const V& n, const V& head,
                                        const V& tail, const V& inverse_scale) noexcept {
    Split<V> r;
    if constexpr (Kernel == Op::exp2) {
        const V d = x - n * 0x1p-5;
        const V ln2{constants::ln2<double>};
        r.hi = d * ln2;
        r.lo = Ops::madd(d, V{0x1.abc9e3b39803fp-56}, Ops::residual(d, ln2, r.hi));
    } else {
        // n has at most 16 bits and the high log has 36. Its product is exact.
        // If the first term is smaller, it is an exact multiple of
        // ulp(x), much coarser than the low product. Subtracting it
        // from the rounded sum recovers the low product plus its error.
        r = fast_sum(x - n * (tables::ln2_hi / 32), n * (-tables::ln2_lo / 32));
    }

    return exp_reconstruct<Kernel, Ops>(r, head, tail, inverse_scale);
}

}  // namespace radix::backend::math
