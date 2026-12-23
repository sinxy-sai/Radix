#pragma once

#include "compensated.hpp"
#include "dispatch.hpp"
#include "exp_coefficients.hpp"
#include "log_tables.hpp"
#include <radix/core/constants.hpp>

namespace radix::backend::math {

// n = 32*k + j. Compute 2^(j/32) * exp(r), optionally minus 2^-k.
// Keep the low word through reconstruction. It decides which subnormal
// to return when scaling a rounded significand would round a second time.
template<Op Kernel, class Ops, class V>
RADIX_KERNEL_INLINE Split<V> exp_kernel(const V& x, const V& n, const V& head,
                                        const V& tail, const V& inverse_scale) noexcept {
    Split<V> r;
    if constexpr (Kernel == Op::exp2) {
        const V d = x - n * 0x1p-5;
        r = multiply<Ops>(Split<V>{d, 0.}, {constants::ln2<double>, 0x1.abc9e3b39803fp-56});
    } else {
        // n has at most 16 bits and the high log has 36. Its product is exact.
        r = sum(x - n * (tables::log_hi[64] / 32), n * (-tables::log_lo[64] / 32));
    }

    // |r| <= ln(2)/64. The quadratic term is much larger than the
    // remaining tail, so include it in the compensated reconstruction.
    const V a = r.hi, z = a * a;
    const V p3 = (1. / 6 + a * (1. / 24)) + z * (1. / 120 + a * (1. / 720));
    const V p7 = (1. / 5040 + a * (1. / 40320)) + z * (1. / 362880);
    const V small = a * z * (p3 + z * z * p7);

    Split<V> base{head, 0.};
    if constexpr (Kernel == Op::expm1) base = sum(head, 0. - inverse_scale);
    const V linear = head * a;
    const V product = linear * a;
    const V low = Ops::residual(head, a, linear) * (1. + 0.5 * a)
                + Ops::residual(linear, a, product) * 0.5;
    const V extra = (head * r.lo + tail) * (1. + a + z * 0.5);
    const auto first = sum(base.hi, linear);
    const auto second = fast_sum(first.hi, product * 0.5);
    const V e = (first.lo + base.lo) + (low + extra);
    return fast_sum(second.hi, second.lo + (e + head * small));
}

}  // namespace radix::backend::math
