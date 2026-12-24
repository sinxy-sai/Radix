#pragma once

#include "kernels/log_kernel.hpp"
#include "scalar_exp.hpp"
#include "sqrt_kernel.hpp"

#include <bit>
#include <cmath>
#include <cstdint>

namespace radix::elementary::detail {

using LogPair = backend::math::Split<double>;

template<class Ops>
RADIX_KERNEL_INLINE grid::Log<double> grid_log(double x) noexcept {
    const auto bits = std::bit_cast<std::uint64_t>(x);
    const int k = static_cast<int>(bits >> 52) - 1023;
    const auto fraction = bits & 0xfffffffffffffULL;
    const auto i = fraction >> grid::log_shift;
    const double scaled = std::bit_cast<double>(fraction | grid::scaled_one);
    const double packed = grid::log_words[2*i];
    const double j = Ops::clear_bits(packed, grid::log_mask);
    return grid::logarithm<Ops>(static_cast<double>(k), scaled, j, packed-j, grid::log_words[2*i+1]);
}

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
double general_log(double x) noexcept {
    if (!(x > 0 && x < constants::infinity<double>)) {
        if (x == 0) return -constants::infinity<double>;
        return x < 0 ? constants::quiet_nan<double> : x;
    }
    if (x == 1.) return 0.;
    namespace math = backend::math;
    const auto l = log_positive<Ops>(x);
    const auto v = math::log_result<Kernel, Ops>(l);
    const double limit = std::abs(l.hi) >= .125 ? math::far_log_limit : math::log_limit;
    if (math::within_limit(v, limit)) return v.hi;
    return refinement::refined_log<Kernel, Ops>(x);
}

inline bool positive_normal(double x) noexcept {
    const auto bits = std::bit_cast<std::uint64_t>(x);
    return bits - 0x0010000000000000ULL < 0x7fe0000000000000ULL;
}

template<backend::Op Kernel, class Ops>
RADIX_KERNEL_INLINE double log_near_one(double x) noexcept {
    const auto bounds = grid::direct<Kernel, Ops>(x-1.);
    if (bounds.lower == bounds.upper) return bounds.lower;
    return refinement::refined_log<Kernel, Ops>(x);
}

// A tighter grid test usually resolves ambiguous endpoints before
// starting the double-double and exact passes.
template<backend::Op Kernel, class Ops>
RADIX_COLD double retry_log(std::uint64_t bits) noexcept {
    const double x = std::bit_cast<double>(bits);
    if (!positive_normal(x)) return general_log<Kernel, Ops>(x);
    const auto l = grid_log<Ops>(x);
    const auto bounds = grid::finish_log<Kernel, Ops>(l, std::abs(l.value.hi));
    if (bounds.lower == bounds.upper) return bounds.lower;
    return refinement::refined_log<Kernel, Ops>(x);
}

template<backend::Op Kernel, class Ops>
RADIX_KERNEL_INLINE double logarithm(double x) noexcept {
    if constexpr (!Ops::fused) {
        return general_log<Kernel, Ops>(x);
    } else if constexpr (Kernel != backend::Op::log2) {
        // Classify once using the sign, exponent and ten table bits.
        // Both direct-path boundaries coincide with cell boundaries.
        constexpr unsigned first = std::bit_cast<std::uint64_t>(1. - grid::direct_limit) >> 42;
        constexpr unsigned last = std::bit_cast<std::uint64_t>(1. + grid::direct_limit) >> 42;
        const auto bits = std::bit_cast<std::uint64_t>(x);
        const auto top = static_cast<unsigned>(bits >> 42);
        if (top - first < last - first) return log_near_one<Kernel, Ops>(x);
        if (top - 1024 < 2046*1024) {
            const auto bounds = scalar_log<Kernel, Ops>(x, top);
            if (same_rounding(bounds)) return bounds.lower;
        }
        return retry_log<Kernel, Ops>(bits);
    } else {
        // Use the same bit pattern as exponent extraction. Only the
        // direct path needs x-1; the subtraction there is exact.
        constexpr auto first = std::bit_cast<std::uint64_t>(1. - grid::direct_limit);
        constexpr auto last = std::bit_cast<std::uint64_t>(1. + grid::direct_limit);
        if (std::bit_cast<std::uint64_t>(x) - first <= last - first)
            return log_near_one<Kernel, Ops>(x);
        if (positive_normal(x)) {
            const auto l = grid_log<Ops>(x);
            const auto bounds = grid::finish_log<Kernel, Ops>(l, std::abs(l.value.hi));
            if (bounds.lower == bounds.upper) return bounds.lower;
            return refinement::refined_log<Kernel, Ops>(x);
        }
        return general_log<Kernel, Ops>(x);
    }
}

template<class Ops>
double general_log1p(double x) noexcept {
    if (x == -1) return -constants::infinity<double>;
    if (x < -1) return constants::quiet_nan<double>;
    if (!(std::abs(x) >= 0x1p-54) || x == constants::infinity<double>) return x;
    // Near zero the residual of 1+x can be comparable to x. Evaluate
    // log1p(x) directly instead of using a linear correction for it.
    namespace math = backend::math;
    LogPair v;
    if (std::abs(x) <= 0x1p-8) {
        v = math::log_reduced<Ops, true>(x, 0., 0.);
    } else {
        const auto u = math::sum(1.0, x);
        const auto l = log_positive<Ops>(u.hi);
        v = math::fast_sum(l.hi, l.lo + u.lo / u.hi);
    }
    if (math::within_limit(v, std::abs(v.hi) >= .125 ? math::far_log_limit : math::log_limit))
        return v.hi;
    return refinement::refined_log<backend::Op::log1p, Ops>(x);
}

template<class Ops>
double log_shifted(double x) noexcept {
    if constexpr (Ops::fused) {
        if (std::abs(x) <= grid::direct_limit) {
            if (std::abs(x) < 0x1p-54) return x;
            const auto bounds = grid::direct<backend::Op::log1p, Ops>(x);
            if (bounds.lower == bounds.upper) return bounds.lower;
            return refinement::refined_log<backend::Op::log1p, Ops>(x);
        }
        if (x > -1. && x < constants::infinity<double>) {
            const auto u = backend::math::sum(1., x);
            auto l = grid_log<Ops>(u.hi);
            l.value.lo += u.lo / u.hi;
            const auto bounds = grid::finish_log<backend::Op::log1p, Ops>(l, std::abs(l.value.hi));
            if (bounds.lower == bounds.upper) return bounds.lower;
            return refinement::refined_log<backend::Op::log1p, Ops>(x);
        }
    }
    return general_log1p<Ops>(x);
}

template<class Ops>
double general_power(double x, double y) noexcept {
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
    // |log(ax)| < 746, so even the larger of these products is
    // strictly inside the rounding interval of one.
    if (ay < 0x1p-65) return 1.;
    namespace math = backend::math;
    const auto p = backend::math::log_times<Ops>(log_positive<Ops, true>(ax), y);
    if (std::abs(p.hi) <= 0x1p-7) {
        // n = 0. Preserve the product residual but skip both exp tables.
        const auto r = backend::math::sum(p.hi, p.lo);
        const auto m = backend::math::exp_reconstruct<backend::Op::exp, Ops>(r, 1., 0., 0.);
        const double v = math::within_limit(m, math::power_limit) ? m.hi
            : refinement::refined_exp<backend::Op::pow, Ops>(ax,y);
        return odd ? -v : v;
    }
    if (p.hi > 710) return odd ? -infinity : infinity;
    if (p.hi < -746) return odd ? -0.0 : 0.0;
    const double encoded = p.hi * (32 * backend::exp_constants::inv_ln2) + backend::math::rounding_bias;
    const double n = encoded - backend::math::rounding_bias;
    const auto i = std::bit_cast<std::uint64_t>(encoded) & 31;
    const int k = static_cast<int>(n) >> 5;
    const auto m = backend::math::pow_kernel<Ops>(p, n, backend::tables::exp_hi[i], backend::tables::exp_lo[i]);
    const double limit = std::abs(p.hi) <= 8. ? math::power_limit : math::large_power_limit;
    double v;
    if (!refinement::scale(m,k,limit,v)) v = refinement::refined_exp<backend::Op::pow, Ops>(ax,y);
    return odd ? -v : v;
}

template<class Ops>
double power(double x, double y) noexcept {
    if constexpr (Ops::fused) {
        const double ay = std::abs(y);
        if (positive_normal(x) && ay <= 1024.) {
            if ((std::bit_cast<std::uint64_t>(y) & 0xfffffffffffffULL) == 0) {
                if (y == 1.) return x;
                if (y == 2.) return x*x;
                if (y == .5) return scalar_sqrt(x);
                if (y == -1.) return 1./x;
            }
            if (ay < 0x1p-65) return 1.;
            const auto l = grid_log<Ops>(x);
            const auto t = backend::math::log_times<Ops>(l.value, y);
            if (std::abs(t.hi) < 700.) {
                double v;
                const double weight = Ops::madd(l.square, ay, grid::pow_floor);
                if (grid_exp<backend::Op::pow, Ops>(t.hi, t.lo, weight, v)) return v;
                return refinement::refined_exp<backend::Op::pow, Ops>(x, y);
            }
        }
    }
    return general_power<Ops>(x, y);
}

}  // namespace radix::elementary::detail
