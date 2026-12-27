#include <radix/elementary.hpp>
#include "elementary/refinement/adaptive.hpp"
#include "elementwise.hpp"
#include "elementary/refinement/narrow.hpp"
#include "kernels/rounding.hpp"
#include "kernels/trig_kernel.hpp"
#include "elementary/refinement/refine.hpp"
#include "elementary/scalar/sign.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>

namespace radix::elementary {
namespace {

using backend::Op;
namespace math = backend::math;
using Ops = math::Portable;

double reduced_turn(double t, bool cosine) noexcept {
    const auto op = cosine ? Op::cospi : Op::sinpi;
    if (std::abs(t) < 0x1p-150) return cosine ? 1. : detail::exact_trig(op, t);
    const auto r = math::multiply<Ops>(math::Split<double>{t * 2, 0.}, {math::half_pi, math::half_pi_low});
    const auto z = math::raw_product<Ops>(r, r);
    const auto v = cosine ? math::cosine<Ops>(z) : math::sine<Ops>(r, z);
    if (math::within_limit(v, math::midpoint_limit<Ops>(1., r.hi, math::circular_guard))) return v.hi;
    const auto series = cosine ? detail::Series::cosine : detail::Series::sine;
    const auto corrected = detail::refine<Ops>(series, r);
    if (math::within_limit(corrected, math::refined_limit)) return corrected.hi;
    return detail::exact_trig(op, t);
}

// Reduce in half turns before introducing pi. The difference a - n/2
// is exact by Sterbenz, including points adjacent to any representable axis.
template <bool Cos, Real T> T turn(T x) noexcept {
    const double a = std::abs(static_cast<double>(x));
    if (!(a < 0x1p52)) {
        if (!std::isfinite(a)) return std::numeric_limits<T>::quiet_NaN();
        if constexpr (!Cos) return std::copysign(T{}, x);
        return a < 0x1p53 && (std::bit_cast<std::uint64_t>(a) & 1) ? T{-1} : T{1};
    }
    // Adding 0.5 in binary64 rounds the predecessor of 0.25 onto
    // the wrong side of the boundary. Scale exactly, then round in integers.
    const auto n = (static_cast<std::uint64_t>(4 * a) + 1) >> 1;
    const auto t = a - .5 * static_cast<double>(n);
    const auto phase = n + Cos;
    if (t == 0 && !(phase & 1)) return Cos ? T{} : std::copysign(T{}, x);
    double v = t == 0 ? 1. : reduced_turn(t, phase & 1);
    if constexpr (std::same_as<T, float>)
        v = detail::narrow(phase & 1 ? Op::cospi : Op::sinpi, v, t);
    return static_cast<T>(detail::toggle_sign(v, Cos ? 0. : static_cast<double>(x), phase >> 1));
}

} // namespace

template <Real T> T sinpi(T x) noexcept {
    return turn<false>(x);
}
template <Real T> T cospi(T x) noexcept {
    return turn<true>(x);
}

RADIX_SIMD_UNARY(sinpi);
RADIX_SIMD_UNARY(cospi);

} // namespace radix::elementary
