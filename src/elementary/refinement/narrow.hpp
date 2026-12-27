#pragma once

#include "core/backend/operations.hpp"

#include <bit>
#include <cstdint>

namespace radix::elementary::detail {

// At every binary32 midpoint a perfectly rounded binary64 result can
// erase the direction of the final rounding. Include ties at zero, at
// the normal boundary and at the transition to infinity.
inline bool single_midpoint(double v) noexcept {
    const auto word = std::bit_cast<std::uint64_t>(v) & 0x7fffffffffffffffULL;
    constexpr auto normal = std::uint64_t{1023 - 126} << 52;
    constexpr auto overflow = std::uint64_t{1023 + 128} << 52;
    if (word >= normal)
        return (word & 0x1fffffff) == 0x10000000 && word < overflow;
    if (word < (std::uint64_t{1023 - 150} << 52)) return false;
    // The subnormal grid has a fixed spacing. Its midpoints are exactly
    // the odd multiples of 2^-150, independent of the input exponent.
    const auto units = std::bit_cast<double>(word) * 0x1p150;
    const auto n = static_cast<unsigned>(units);
    return (n & 1) && units == n;
}

float resolve_midpoint(backend::Op op, double v, double x, double y) noexcept;

inline float narrow(backend::Op op, double v, double x, double y = 1.) noexcept {
    if (single_midpoint(v)) [[unlikely]] return resolve_midpoint(op, v, x, y);
    return static_cast<float>(v);
}

} // namespace radix::elementary::detail
