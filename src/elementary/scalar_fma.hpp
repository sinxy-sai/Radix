#pragma once

#include "backend/fused_power.hpp"
#include "backend/scalar_tables.hpp"
#include <bit>
#include <cstdint>

namespace radix::elementary::detail {

namespace scalar = backend::scalar;

inline constexpr double scalar_exp_guard = 0x1p-63;
inline constexpr double scalar_log_guard = 0x1p-64;

// Both constructions have finite, ordered endpoints. One ordered comparison
// tests equality, including at powers of two with unequal adjacent spacings.
RADIX_KERNEL_INLINE bool same_rounding(backend::grid::Endpoints<double> bounds) noexcept {
    return bounds.lower >= bounds.upper;
}

// Bring the scale into the final FMA. The low ten bits of encoded
// cancel the bias already subtracted from the head in the table.
template<class Ops>
RADIX_KERNEL_INLINE backend::grid::Endpoints<double> scalar_exp(double x) noexcept {
    constexpr double bias = backend::math::rounding_bias;
    const double encoded = Ops::madd(x, 1024*backend::exp_constants::inv_ln2, bias);
    const auto bits = std::bit_cast<std::uint64_t>(encoded);
    const auto& cell = scalar::powers[bits & 1023];
    const double h = std::bit_cast<double>(cell.biased + (bits << 42));
    const double n = encoded - bias;
    // The FMA remainder is exact on a 2^-64 grid for nonzero n.
    // Compute n*(1+a) during the lookup. The guard covers the omitted
    // a*relative cross term as well as the degree-four approximation.
    const double a = Ops::madd(n, -scalar::step, x);
    const double e = Ops::madd(Ops::madd(n, a, n), -scalar::step_low, cell.relative);
    const double z = a*a;
    const double p = Ops::madd(a, scalar::cubic, .5);
    const double small = Ops::madd(z, Ops::madd(z, 1./24, p), e);
    return {Ops::madd(h, (a - scalar_exp_guard) + small, h),
            Ops::madd(h, (a + scalar_exp_guard) + small, h)};
}

// The log table and the polynomial use the requested base throughout.
// The leading sum and its residual overlap evaluation of the nonlinear part.
template<backend::Op Kernel, class Ops>
RADIX_KERNEL_INLINE backend::grid::Endpoints<double> scalar_log(double x, unsigned top) noexcept {
    static_assert(Kernel == backend::Op::log || Kernel == backend::Op::log10);
    constexpr bool ten = Kernel == backend::Op::log10;
    constexpr auto head = ten ? scalar::decimal : scalar::natural;
    constexpr auto low = ten ? scalar::decimal_low : backend::grid::tails;
    constexpr auto c = ten ? scalar::decimal_terms : scalar::natural_terms;
    const double k = static_cast<int>(top >> 10) - 1023;
    const auto i = top & 1023;
    // r lies on a 2^-62 grid. Cell 1023 has inverse 1/2 in both bases.
    const double r = Ops::madd(Ops::significand(x), scalar::inverse[i], -1.);
    const double base = Ops::madd(k, head[1023], head[i]);
    const double extra = Ops::madd(k, low[1023], low[i]);
    const auto a = ten ? backend::math::add_product<Ops>(base, r, scalar::scale)
                       : backend::math::fast_sum(base, r);
    const double z = r*r;
    const double p = Ops::madd(r, c[1], c[0]);
    const double q = Ops::madd(r, c[3], c[2]);
    const double tail = Ops::madd(z, Ops::madd(z, q, p), extra);
    return {a.hi + ((a.lo - scalar_log_guard) + tail),
            a.hi + ((a.lo + scalar_log_guard) + tail)};
}

}  // namespace radix::elementary::detail
