#pragma once

#include "backend/exp_kernel.hpp"
#include <bit>
#include <cmath>
#include <cstdint>

namespace radix::elementary::detail {

inline double binary_scale(int k) noexcept {
    // Caller restricts k to the normal binary64 exponent range.
    return std::bit_cast<double>(static_cast<std::uint64_t>(k + 1023) << 52);
}

inline double subnormal(backend::math::Split<double> m, int k) noexcept {
    // Work in units of denorm_min. The high word is scaled exactly, so
    // its distance from the nearest midpoint is exact too.
    const double units = m.hi * binary_scale(k + 1074);
    auto integer = static_cast<std::uint64_t>(units);
    const double fraction = units - static_cast<double>(integer);
    if (fraction > 0.5 || (fraction == 0.5 && (m.lo > 0 || (m.lo == 0 && (integer & 1)))))
        ++integer;
    return std::bit_cast<double>(integer);
}

RADIX_KERNEL_INLINE double scale_result(backend::math::Split<double> value, int k) noexcept {
    if (k < -1022 || (k == -1022 && value.hi < 1)) return subnormal(value, k);
    if (k > 1023) return std::ldexp(value.hi, k);
    return value.hi * binary_scale(k);
}

template<backend::Op Kernel, class Ops>
double exponential(double x) noexcept {
    using backend::Op;
    namespace table = backend::tables;
    constexpr bool two = Kernel == Op::exp2, minus_one = Kernel == Op::expm1;
    if (!(x > (two ? -1075. : minus_one ? -38. : -746.))) {
        if (std::isnan(x)) return x;
        return minus_one ? -1. : 0.;
    }
    if (x >= (two ? 1024. : 710.)) return constants::infinity<double>;
    if constexpr (!two) {
        if (x == backend::math::exp_halfway<Kernel>) return backend::math::exp_successor<Kernel>;
    }
    if (std::abs(x) < 0x1p-55) return minus_one ? x : 1.;
    // n is zero on this whole interval. Bypass the table and scaling.
    if (std::abs(x) <= (two ? 0x1p-6 : 0x1p-7))
        return backend::math::exp_kernel<Kernel, Ops>(x, 0., 1., 0., 1.).hi;

    const double step = x * (two ? 32. : 32 * backend::exp_constants::inv_ln2);
    const double encoded = step + backend::math::rounding_bias;
    const double n = encoded - backend::math::rounding_bias;
    const int k = static_cast<int>(n) >> 5;
    const auto i = std::bit_cast<std::uint64_t>(encoded) & 31;
    const double inverse = minus_one && k <= 1022 ? binary_scale(-k) : 0.; // k >= -55 for expm1
    const auto value = backend::math::exp_kernel<Kernel, Ops>(
        x, n, table::exp_hi[i], table::exp_lo[i], inverse);
    return scale_result(value, k);
}

}  // namespace radix::elementary::detail
