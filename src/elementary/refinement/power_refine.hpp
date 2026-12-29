#pragma once

#include "adaptive.hpp"
#include "elementary/kernels/log_kernel.hpp"
#include "elementary/tables/power_refinement.hpp"
#include "elementary/kernels/rounding.hpp"
#include "refine.hpp"

#include <bit>
#include <cmath>
#include <cstdint>

namespace radix::elementary::detail {

inline double binary_scale(int k) noexcept {
    // Caller restricts k to the normal binary64 exponent range.
    return std::bit_cast<double>(static_cast<std::uint64_t>(k + 1023) << 52);
}

namespace refinement {

inline Pair add(Pair a, Pair b) noexcept {
    const auto s = math::sum(a.hi, b.hi);
    return math::sum(s.hi, s.lo + (a.lo + b.lo));
}

// The log grid is the same as on the first pass, but extra retains
// the third table words as well as the product and sum residuals.
template<class Ops>
Pair logarithm(double x) noexcept {
    using namespace backend::tables;
    int e;
    const double m = std::frexp(x, &e)*2.;
    const double k = e-1;
    const auto i = (std::bit_cast<std::uint64_t>(m) >> math::log_shift) & 255;
    const double j = std::bit_cast<double>(std::bit_cast<std::uint64_t>(log_packed[i]) & ~math::log_mask);
    const double r = Ops::fused ? Ops::madd(m, j/256, -1.) : Ops::difference(-1., -m, j/256);
    const double base = k*ln2_hi + (log_packed[i]-j);
    const Pair extra = add(math::multiply<Ops>(Pair{k,0}, Pair{ln2_lo,log_residual[255]}),
                           {log_lo[i],log_residual[i]});
    const Pair t{r,0};
    const auto l = math::multiply<Ops>(t, evaluate<Ops>(t, log_extended));
    return add(add({base,0}, l), extra);
}

template<backend::Op Kernel, class Ops>
RADIX_COLD double refined_log(double x) noexcept {
    Pair v;
    if constexpr (Kernel == backend::Op::log1p) {
        if (std::abs(x) <= 0x1p-8) {
            const Pair t{x,0};
            v = math::multiply<Ops>(t, evaluate<Ops>(t, backend::tables::log_extended));
        } else {
            const auto u = math::sum(1., x);
            v = add(logarithm<Ops>(u.hi), {u.lo / u.hi, 0});
        }
    } else {
        v = math::log_result<Kernel, Ops>(logarithm<Ops>(x));
    }
    if (math::within_limit(v, math::refined_limit)) return v.hi;
    return exact_positive(Kernel,x);
}

// A normal significand passing the first test has no nearer neighbor.
// On the coarser subnormal grid its high word can itself be a midpoint.
// Then the low word must also have a certified sign.
inline bool gradual(Pair v, int k, double limit, double& out) noexcept {
    const double units = v.hi * binary_scale(k + 1074);
    auto integer = static_cast<std::uint64_t>(units);
    const double fraction = units - static_cast<double>(integer);
    // The margin is (2^-53 - limit) / 2 in relative units.
    if (fraction == .5 && std::abs(v.lo) <= (0x1p-53 - limit)*0.5*v.hi) return false;
    if (fraction > .5 || (fraction == .5 && v.lo > 0)) ++integer;
    out = std::bit_cast<double>(integer);
    return true;
}

RADIX_KERNEL_INLINE bool scale(Pair v, int k, double limit, double& out) noexcept {
    if (!math::within_limit(v, limit)) return false;
    if (static_cast<unsigned>(k+1021) > 2044u) {
        if (k < -1022 || (k == -1022 && v.hi < 1)) return gradual(v, k, limit, out);
        out = std::ldexp(v.hi, k);
        return true;
    }
    const auto shift = static_cast<std::uint64_t>(k) << 52;
    out = std::bit_cast<double>(std::bit_cast<std::uint64_t>(v.hi) + shift);
    return true;
}

template<backend::Op Kernel, class Ops>
Pair exp_significand(Pair p, int& k) noexcept {
    using namespace backend::tables;
    using backend::Op;
    constexpr bool two = Kernel == Op::exp2;
    const double encoded = p.hi * (two ? 32. : 32*backend::exp_constants::inv_ln2) + math::rounding_bias;
    const double n = encoded - math::rounding_bias;
    k = static_cast<int>(n) >> 5;
    const auto i = std::bit_cast<std::uint64_t>(encoded) & 31;
    Pair r;
    if constexpr (two) {
        r = math::multiply<Ops>(Pair{p.hi-n/32,0}, Pair{constants::ln2<double>,0x1.abc9e3b39803fp-56});
    } else {
        const Pair low{ln2_lo,log_residual[255]};
        r = add(math::sum(p.hi - n*(ln2_hi/32), p.lo), math::multiply<Ops>(Pair{-n/32,0},low));
    }
    const auto delta = math::multiply<Ops>(r, evaluate<Ops>(r, exp_extended));
    const Pair center{exp_hi[i],exp_lo[i]};
    auto base = center;
    if constexpr (Kernel == Op::expm1) {
        if (k <= 1022) base = add(center, {-binary_scale(-k),0});
    }
    return add(base, math::multiply<Ops>(center, delta));
}

template<backend::Op Kernel, class Ops>
Pair exp_significand(double x, double y, int& k) noexcept {
    Pair p{x, 0.};
    if constexpr (Kernel == backend::Op::pow) p = math::multiply<Ops>(logarithm<Ops>(x), Pair{y,0});
    return exp_significand<Kernel, Ops>(p, k);
}

template<backend::Op Kernel, class Ops>
RADIX_COLD double refined_exp(double x, double y = 1.) noexcept {
    int k;
    const auto v = exp_significand<Kernel, Ops>(x, y, k);
    double out;
    if (scale(v, k, math::refined_limit, out)) return out;
    return exact_positive(Kernel,x,y);
}

}  // namespace refinement
}  // namespace radix::elementary::detail
