#pragma once

#include "backend/refinement.hpp"

#include <cstddef>

namespace radix::elementary::detail {

enum class Series { sine, cosine, arcsine, arctangent };

namespace refinement {

namespace math = backend::math;
using Pair = math::Split<double>;

// Keep the product and addition residuals. The next Horner step can
// accept an unnormalized pair, so normalize only once at the end.
template<class Ops>
RADIX_KERNEL_INLINE Pair step(Pair c, Pair x, Pair y) noexcept {
    const auto p = math::raw_product<Ops>(x, y);
    const auto s = math::sum(c.hi, p.hi);
    return {s.hi, s.lo + (c.lo + p.lo)};
}

// Two independent chains shorten the dependency on the previous product.
// Both the coefficients and intermediate results retain their low words.
template<class Ops, std::size_t N>
Pair evaluate(Pair z, const Pair (&c)[N]) noexcept {
    static_assert(N >= 2);
    const auto w = math::multiply<Ops>(z, z);
    constexpr auto pairs = N / 2;
    Pair odd = c[2 * pairs - 2], even = c[2 * pairs - 1];
    if constexpr (N % 2 == 1) odd = step<Ops>(odd, w, c[N - 1]);
    for (std::size_t i = pairs - 1; i > 0; --i) {
        odd = step<Ops>(c[2 * i - 2], w, odd);
        even = step<Ops>(c[2 * i - 1], w, even);
    }
    const auto p = step<Ops>({1., 0.}, z, step<Ops>(odd, z, even));
    return math::fast_sum(p.hi, p.lo);
}

}  // namespace refinement

// The input is already reduced. Keep the low word through the caller's
// quadrant, half-angle or quotient reconstruction.
template<class Ops>
[[nodiscard]] refinement::Pair refine(Series series, refinement::Pair x) noexcept {
    using namespace backend::tables;
    using refinement::evaluate;
    using backend::math::multiply;
    const auto z = multiply<Ops>(x, x);
    switch (series) {
        case Series::cosine: return evaluate<Ops>(z, cos_extended);
        case Series::arcsine: return multiply<Ops>(x, evaluate<Ops>(z, asin_extended));
        case Series::arctangent: return multiply<Ops>(x, evaluate<Ops>(z, atan_extended));
        default: return multiply<Ops>(x, evaluate<Ops>(z, sin_extended));
    }
}

}  // namespace radix::elementary::detail
