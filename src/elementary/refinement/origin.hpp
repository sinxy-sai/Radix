#pragma once

#include "core/backend/operations.hpp"
#include "elementary/kernels/trig_kernel.hpp"

#include <bit>
#include <cmath>
#include <cstdint>

namespace radix::elementary::detail {

// Close to the origin the first nonlinear term is much smaller than
// the leading value. Keep its own low word. Renormalizing the whole
// result to two words first can discard the side of the midpoint.
namespace origin {

inline constexpr double radius = 0x1p-21;
inline constexpr double acos_radius = 0x1p-42;
inline constexpr double guard = 0x1p-118;
inline constexpr double half_pi_tail = -0x1.f1976b7ed8fbcp-110;
using Correction = backend::math::Split<double>;

// The base and its two neighbors are positive normal numbers.
// d.lo is much smaller than either spacing, so at most one boundary
// can be crossed. The subtraction at that boundary is exact.
inline bool rounded(double base, Correction d, double& value) noexcept {
    const auto s = backend::math::fast_sum(base, d.hi);
    const auto word = std::bit_cast<std::uint64_t>(s.hi);
    const bool down = s.lo < 0;
    const double next = std::bit_cast<double>(down ? word - 1 : word + 1);
    const double gap = (s.lo - .5 * (next - s.hi)) + d.lo;
    if (std::abs(gap) <= base * guard) return false;
    value = (gap < 0) == down ? next : s.hi;
    return true;
}

template <backend::Op Kernel, class Ops> inline bool refine(double x, double& value) noexcept {
    using backend::Op;
    if constexpr (Kernel == Op::acos) {
        if (!(std::abs(x) <= acos_radius)) return false;
        auto d = backend::math::sum(backend::math::half_pi_low, -x);
        d.lo += half_pi_tail;
        return rounded(backend::math::half_pi, d, value);
    } else {
        const double a = std::abs(x);
        if (!(a >= 0x1p-27 && a <= radius)) return false;
        const double z = a * a, e = Ops::residual(a, a, z);
        if constexpr (Kernel == Op::cos) {
            return rounded(1., {-.5 * z, z * z / 24 - .5 * e}, value);
        } else {
            static_assert(Kernel == Op::sin || Kernel == Op::tan || Kernel == Op::asin || Kernel == Op::atan);
            constexpr double c3 = Kernel == Op::sin    ? -1. / 6
                                  : Kernel == Op::asin ? 1. / 6
                                  : Kernel == Op::tan  ? 1. / 3
                                                       : -1. / 3;
            constexpr double c5 = Kernel == Op::sin    ? 1. / 120
                                  : Kernel == Op::asin ? 3. / 40
                                  : Kernel == Op::tan  ? 2. / 15
                                                       : 1. / 5;
            const auto cube = backend::math::raw_product<Ops>(Correction{z, e}, Correction{a, 0});
            // The rounded thirds and sixths are low in magnitude by
            // exactly 2^-54 relative to the corresponding rational.
            const auto d = backend::math::raw_product<Ops>(cube, Correction{c3, c3 * 0x1p-54 + z * c5});
            if (!rounded(a, d, value)) return false;
            if (x < 0) value = -value;
            return true;
        }
    }
}

} // namespace origin
} // namespace radix::elementary::detail
