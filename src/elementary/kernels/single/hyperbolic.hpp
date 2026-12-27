#pragma once

#include "elementary/kernels/polynomial.hpp"
#include "core/backend/operations.hpp"

namespace radix::backend::math {

// The same convergent gives tan(x)/x at -x^2 and tanh(x)/x
// at x^2. The common scale is exact and cancels on division.
namespace tangent_fraction {
inline constexpr double numerator[]{13749310575., 1964187225., 64324260., 675675., 2145., 1.};
inline constexpr double denominator[]{13749310575., 6547290750., 413513100., 7567560., 45045., 66.};
} // namespace tangent_fraction

// For |x| <= 2 use positive-coefficient series, and the eleventh
// convergent of the continued fraction for tanh(x)/x. The input square
// is exact in binary64, even at the smallest binary32 subnormal.
inline constexpr double float_hyperbolic_guard = 0x1p-40;

template <Op K, class Ops, class V> RADIX_KERNEL_INLINE V float_hyperbolic(V x) noexcept {
    const V z = x * x;
    if constexpr (K == Op::tanh) {
        return (x * polynomial<Ops>(tangent_fraction::numerator, z)) /
               polynomial<Ops>(tangent_fraction::denominator, z);
    } else if constexpr (K == Op::sinh) {
        constexpr double odd[]{1.,
                               1. / 6,
                               1. / 120,
                               1. / 5040,
                               1. / 362880,
                               1. / 39916800,
                               1. / 6227020800.,
                               1. / 1307674368000.,
                               1. / 355687428096000.,
                               1. / 121645100408832000.};
        return x * polynomial<Ops>(odd, z);
    } else {
        static_assert(K == Op::cosh);
        constexpr double even[]{1.,
                                .5,
                                1. / 24,
                                1. / 720,
                                1. / 40320,
                                1. / 3628800,
                                1. / 479001600,
                                1. / 87178291200.,
                                1. / 20922789888000.,
                                1. / 6402373705728000.};
        return polynomial<Ops>(even, z);
    }
}

} // namespace radix::backend::math
