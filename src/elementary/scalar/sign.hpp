#pragma once

#include <bit>
#include <cmath>
#include <cstdint>

namespace radix::elementary::detail {

// Merge the input sign and quadrant without branching on either one.
// A negative reduced argument may already have given value a sign.
inline double toggle_sign(double value, double input, std::uint64_t flip) noexcept {
    constexpr auto sign = std::uint64_t{1} << 63;
    const auto mask = (std::bit_cast<std::uint64_t>(input) & sign) ^ (flip << 63);
    return std::bit_cast<double>(std::bit_cast<std::uint64_t>(value) ^ mask);
}

// Inline even on platforms where std::copysign calls the C runtime.
inline double copy_sign(double value, double input) noexcept {
    constexpr auto sign = std::uint64_t{1} << 63;
    const auto magnitude = std::bit_cast<std::uint64_t>(value) & ~sign;
    return std::bit_cast<double>(magnitude | (std::bit_cast<std::uint64_t>(input) & sign));
}

// Keep floating inputs in registers on FMA builds.
template <class Ops> inline double copy_sign(double value, double input) noexcept {
    if constexpr (Ops::fused) return Ops::signed_magnitude(std::abs(value), input);
    return copy_sign(value, input);
}

}  // namespace radix::elementary::detail
