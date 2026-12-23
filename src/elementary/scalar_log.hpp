#pragma once

#include "backend/log_kernel.hpp"
#include "scalar_exp.hpp"
#include "sqrt_kernel.hpp"

#include <bit>
#include <cmath>
#include <cstdint>

namespace radix::elementary::detail {

using LogPair = backend::math::Split<double>;

// Cells 254 and 255 below 1 and cell 0 above it give base = extra = 0.
// Use exactly the same reduced argument as the generic table path.
template<class Ops, bool Power = false>
RADIX_KERNEL_INLINE LogPair log_positive(double x) noexcept {
    if constexpr (!Power) {
        if (std::abs(x - 1.) < 0x1p-8)
            return backend::math::log_reduced<Ops, true>(x - 1., 0., 0.);
    }
    int correction = 0;
    if (x < 0x1p-1022) {
        x *= 0x1p54;
        correction = -54;
    }
    namespace math = backend::math;
    const auto bits = std::bit_cast<std::uint64_t>(x);
    const int k = static_cast<int>(bits >> 52) - 1023 + correction;
    const std::uint64_t fraction = bits & 0xfffffffffffffULL;
    const auto i = fraction >> math::log_shift;
    const double scaled = std::bit_cast<double>(fraction | math::scaled_one);
    const double packed = backend::tables::log_packed[i];
    const double j = std::bit_cast<double>(std::bit_cast<std::uint64_t>(packed) & ~math::log_mask);
    return math::log_kernel<Ops, Power>(static_cast<double>(k), scaled, j, packed - j,
                                       backend::tables::log_lo[i]);
}

template<backend::Op Kernel, class Ops>
double logarithm(double x) noexcept {
    if (!(x > 0 && x < constants::infinity<double>)) {
        if (x == 0) return -constants::infinity<double>;
        return x < 0 ? constants::quiet_nan<double> : x;
    }
    return backend::math::log_result<Kernel, Ops>(log_positive<Ops>(x));
}

template<class Ops>
double log_shifted(double x) noexcept {
    if (x == -1) return -constants::infinity<double>;
    if (x < -1) return constants::quiet_nan<double>;
    if (!(std::abs(x) >= 0x1p-54) || x == constants::infinity<double>) return x;
    // Near zero the residual of 1+x can be comparable to x. Evaluate
    // log1p(x) directly instead of using a linear correction for it.
    if (std::abs(x) <= 0x1p-8)
        return backend::math::log_reduced<Ops, true>(x, 0., 0.).hi;
    const auto u = backend::math::sum(1.0, x);
    const auto l = log_positive<Ops>(u.hi);
    return l.hi + (l.lo + u.lo / u.hi);
}

// A rounded significand of 1 at exponent -1075 is exactly halfway
// between zero and denorm_min. Decide before the second rounding.
inline bool above_half_min(double base, double y, LogPair p) noexcept {
    int exponent;
    if (std::frexp(base, &exponent) == 0.5) {
        // The exact power-of-two tie rounds to even (zero).
        const auto z = backend::math::multiply(LogPair{static_cast<double>(exponent - 1), 0}, {y, 0});
        return (z.hi + 1075) + z.lo > 0;
    }
    const auto boundary = backend::math::multiply(LogPair{-1075, 0}, {constants::ln2<double>, 0x1.abc9e3b39803fp-56});
    return (p.hi - boundary.hi) + (p.lo - boundary.lo) > 0;
}

template<class Ops>
double power(double x, double y) noexcept {
    constexpr double infinity = constants::infinity<double>;
    if (y == 0 || x == 1) return 1;
    const double ax = std::abs(x), ay = std::abs(y);
    bool odd = false;
    if (!(x > 0 && x < infinity && ay < infinity)) {
        if (std::isnan(x) || std::isnan(y)) return constants::quiet_nan<double>;
        if (ay == infinity) {
            if (ax == 1) return 1;
            return (ax > 1) == (y > 0) ? infinity : 0;
        }
        // All representable binary64 integers at and above 2^53 are even.
        if (std::signbit(x) && ay < 0x1p53) {
            const auto n = static_cast<std::uint64_t>(ay);
            const bool integer = static_cast<double>(n) == ay;
            if (!integer && ax != 0 && ax != infinity) return constants::quiet_nan<double>;
            odd = integer && (n & 1u);
        }
        if (ax == 0 || ax == infinity) {
            const double v = (ax == infinity) == (y > 0) ? infinity : 0;
            return odd ? -v : v;
        }
        if (ax == 1) return odd ? -1 : 1;
    }
    if (y == 1) return x;
    if (y == -1) return 1 / x;
    if (y == 2) return x * x;
    if (y == 0.5) return scalar_sqrt(x);
    // For any other binary64 base, such a large exponent must saturate.
    if (ay >= 0x1p64) return (ax > 1) == (y > 0) ? infinity : 0;
    const auto p = backend::math::log_times<Ops>(log_positive<Ops, true>(ax), y);
    if (std::abs(p.hi) <= 0x1p-7) {
        // n = 0. Preserve the product residual but skip both exp tables.
        const auto r = backend::math::sum(p.hi, p.lo);
        const auto m = backend::math::exp_reconstruct<backend::Op::exp, Ops>(r, 1., 0., 0.);
        return odd ? -m.hi : m.hi;
    }
    if (p.hi > 710) return odd ? -infinity : infinity;
    if (p.hi < -746) return odd ? -0.0 : 0.0;
    const double encoded = p.hi * (32 * backend::exp_constants::inv_ln2) + backend::math::rounding_bias;
    const double n = encoded - backend::math::rounding_bias;
    const auto i = std::bit_cast<std::uint64_t>(encoded) & 31;
    const int k = static_cast<int>(n) >> 5;
    const auto m = backend::math::pow_kernel<Ops>(p, n, backend::tables::exp_hi[i], backend::tables::exp_lo[i]);
    const double v = k == -1075 && m.hi == 1
        ? (above_half_min(ax, y, p) ? 0x1p-1074 : 0.) : scale_result(m, k);
    return odd ? -v : v;
}

}  // namespace radix::elementary::detail
