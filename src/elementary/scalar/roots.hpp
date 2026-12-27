#pragma once

#include "elementary/kernels/cube.hpp"
#include <radix/core/constants.hpp>
#include <radix/core/types.hpp>
#include "sign.hpp"

#include <bit>
#include <cmath>
#include <cstdint>

namespace radix::elementary::detail {

double cube_midpoint(double m, double lower, double upper) noexcept;

// A binary32 midpoint has at most 25 significant bits, so its square
// is exact in binary64. The cube is an odd multiple of 2^-72 and
// cannot equal the normalized binary32 input. Only the sign is needed.
template <class Ops> inline float cube_midpoint(double m, float lower, float upper) noexcept {
    const double mid = (double(lower) + upper) * .5;
    return Ops::difference(m, mid, mid * mid) > 0 ? upper : lower;
}

template <Real T, class Ops> T cube_root(T input) noexcept {
    using namespace backend;
    const double x = std::abs(static_cast<double>(input));
    if (!(x > 0 && x < constants::infinity<double>)) return input;
    auto raw = std::bit_cast<std::uint64_t>(x);
    auto e = static_cast<unsigned>(raw >> 52);
    int adjust = 0;
    if (!e) {
        raw = std::bit_cast<std::uint64_t>(x * 0x1p54);
        e = static_cast<unsigned>(raw >> 52);
        adjust = -18;
    }
    const auto i = static_cast<unsigned>((raw >> 48) & 15);
    const auto fraction = raw & 0x000fffffffffffffULL;
    const auto scale = std::bit_cast<double>(std::uint64_t(682 + int(e / 3) + adjust) << 52);
    const auto a = std::bit_cast<double>(fraction | 0x3ff0000000000000ULL);
    const auto t = (a - (33 + 2 * i) * 0x1p-5) * tables::cube_inverse[i];
    const auto r = math::cube_seed<Ops>(t, tables::cube_base[16 * (e % 3) + i]);
    double delta = 0., guard = math::cube_seed_guard;
    const double m = std::bit_cast<double>(fraction | (std::uint64_t(1023 + e % 3) << 52));
    if constexpr (std::same_as<T, double>) {
        delta = math::cube_correction<Ops>(m, r);
        guard = math::cube_step_guard;
    }
    const auto lo = static_cast<T>(r + (delta - guard));
    const auto hi = static_cast<T>(r + (delta + guard));
    T v = lo;
    if (lo != hi) {
        if constexpr (std::same_as<T, float>)
            v = cube_midpoint<Ops>(m, lo, hi);
        else
            v = cube_midpoint(m, lo, hi);
    }
    return static_cast<T>(copy_sign(v * scale, input));
}

} // namespace radix::elementary::detail
