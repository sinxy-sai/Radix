#pragma once

#include "power_refine.hpp"
#include "scalar_fma.hpp"
#include <bit>
#include <cmath>
#include <cstdint>

namespace radix::elementary::detail {

namespace grid = backend::grid;

// Normal-range FMA path only. The low index bits select a table
// cell and the next eleven bits encode the signed exponent increment.
template<backend::Op Kernel, class Ops>
RADIX_KERNEL_INLINE bool grid_exp(double x, double tail, double weight, double& out) noexcept {
    using backend::Op;
    constexpr bool two = Kernel == Op::exp2;
    // For pow choose the cell from the leading product while its
    // correction is still in flight. The wider radius is budgeted.
    const double encoded = Ops::madd(x, two ? 512. : grid::steps, backend::math::rounding_bias);
    const double n = encoded - backend::math::rounding_bias;
    const auto bits = std::bit_cast<std::uint64_t>(encoded);
    const auto i = bits & 511;
    const auto shift = (bits ^ i) << (52 - grid::exp_bits);
    const double inv = Kernel == Op::expm1
        ? std::bit_cast<double>(0x3ff0000000000000ULL - shift) : 0.;
    const auto r = grid::reduce<Kernel, Ops>(x, n, tail);
    const auto v = grid::reconstruct<Kernel, Ops>(r, grid::power_words[2*i], grid::power_words[2*i+1], inv);
    const auto bounds = grid::finish_exp<Kernel, Ops>(v, weight);
    out = std::bit_cast<double>(0x3ff0000000000000ULL + shift) * bounds.lower;
    return bounds.lower == bounds.upper;
}

template<backend::Op Kernel, class Ops>
double general_exp(double x) noexcept {
    using backend::Op;
    namespace table = backend::tables;
    constexpr bool two = Kernel == Op::exp2, minus_one = Kernel == Op::expm1;
    if (!(x > (two ? -1075. : minus_one ? -38. : -746.))) {
        if (std::isnan(x)) return x;
        return minus_one ? -1. : 0.;
    }
    if (x >= (two ? 1024. : 710.)) return constants::infinity<double>;
    namespace math = backend::math;
    constexpr double limit = minus_one ? math::expm1_limit : math::exp_limit;
    if (std::abs(x) < 0x1p-55) return minus_one ? x : 1.;
    // n is zero on this whole interval. Bypass the table and scaling.
    if (std::abs(x) <= (two ? 0x1p-6 : 0x1p-7)) {
        const auto v = math::exp_kernel<Kernel, Ops>(x, 0., 1., 0., 1.);
        if (math::within_limit(v, limit)) return v.hi;
        return refinement::refined_exp<Kernel, Ops>(x);
    }

    const double step = x * (two ? 32. : 32 * backend::exp_constants::inv_ln2);
    const double encoded = step + backend::math::rounding_bias;
    const double n = encoded - backend::math::rounding_bias;
    const int k = static_cast<int>(n) >> 5;
    const auto i = std::bit_cast<std::uint64_t>(encoded) & 31;
    const double inverse = minus_one && k <= 1022 ? binary_scale(-k) : 0.; // k >= -55 for expm1
    const auto value = backend::math::exp_kernel<Kernel, Ops>(
        x, n, table::exp_hi[i], table::exp_lo[i], inverse);
    double out;
    if (refinement::scale(value, k, limit, out)) return out;
    return refinement::refined_exp<Kernel, Ops>(x);
}

// Keep the original input in an integer register across the fast path.
// Both exceptional inputs and uncertain roundings can tail-call here.
template<class Ops>
RADIX_COLD double retry_exp(std::uint64_t bits) noexcept {
    const double x = std::bit_cast<double>(bits);
    if (!(std::abs(x) <= 700.)) return general_exp<backend::Op::exp, Ops>(x);
    double out;
    if (grid_exp<backend::Op::exp, Ops>(x, 0., 1., out)) return out;
    return refinement::refined_exp<backend::Op::exp, Ops>(x);
}

template<backend::Op Kernel, class Ops>
RADIX_KERNEL_INLINE double exponential(double x) noexcept {
    if constexpr (Ops::fused && Kernel == backend::Op::exp) {
        const auto bits = std::bit_cast<std::uint64_t>(x);
        // 700 has a zero low word. Test |x| < 700 from the high word,
        // including either sign of zero and excluding every NaN.
        constexpr unsigned limit = std::bit_cast<std::uint64_t>(700.) >> 32;
        const auto magnitude = static_cast<unsigned>(bits >> 32) & 0x7fffffffu;
        if (magnitude < limit) {
            const auto bounds = scalar_exp<Ops>(x);
            if (same_rounding(bounds)) return bounds.lower;
        }
        return retry_exp<Ops>(bits);
    } else if constexpr (Ops::fused) {
        constexpr bool two = Kernel == backend::Op::exp2, minus = Kernel == backend::Op::expm1;
        if constexpr (two) {
            if (std::abs(x) <= 1021.) {
                const auto bounds = scalar_exp2<Ops>(x);
                if (same_rounding(bounds)) return bounds.lower;
            }
        }
        if constexpr (minus) {
            if (std::abs(x) <= grid::direct_limit) {
                if (std::abs(x) < 0x1p-55) return x;
                const auto bounds = grid::direct<Kernel, Ops>(x);
                if (bounds.lower == bounds.upper) return bounds.lower;
                return refinement::refined_exp<Kernel, Ops>(x);
            }
            if (x >= -8.5 && x <= 32.) {
                const auto bounds = scalar_expm1<Ops>(x);
                if (same_rounding(bounds)) return bounds.lower;
            }
        }
        if (std::abs(x) <= (two ? 1022. : 700.) && (!minus || x > -18.)) {
            double out;
            if (grid_exp<Kernel, Ops>(x, 0., 1., out)) return out;
            return refinement::refined_exp<Kernel, Ops>(x);
        }
        return general_exp<Kernel, Ops>(x);
    } else {
        return general_exp<Kernel, Ops>(x);
    }
}

}  // namespace radix::elementary::detail
