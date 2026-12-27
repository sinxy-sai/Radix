#pragma once

#include "core/backend/compensated.hpp"
#include <array>
#include <bit>
#include <cstdint>
#if defined(_MSC_VER) && defined(_M_X64)
#include <intrin.h>
#endif

namespace radix::elementary::detail {

namespace angle_grid {

struct Window {
    std::uint64_t low, middle, high;
};
extern const std::array<Window, 128> windows;

inline std::uint64_t multiply_add(std::uint64_t a, std::uint64_t b, std::uint64_t& carry) noexcept {
    std::uint64_t lo, hi;
#if defined(_MSC_VER) && defined(_M_X64)
    lo = _umul128(a, b, &hi);
#elif defined(__SIZEOF_INT128__)
    const auto product = static_cast<__uint128_t>(a) * b;
    lo = static_cast<std::uint64_t>(product);
    hi = static_cast<std::uint64_t>(product >> 64);
#else
    const std::uint64_t al = static_cast<std::uint32_t>(a), ah = a >> 32;
    const std::uint64_t bl = static_cast<std::uint32_t>(b), bh = b >> 32;
    const auto p = al * bl, q = ah * bl + (p >> 32), r = al * bh + static_cast<std::uint32_t>(q);
    lo = (r << 32) | static_cast<std::uint32_t>(p);
    hi = ah * bh + (q >> 32) + (r >> 32);
#endif
    const auto v = lo + carry;
    carry = hi + (v < lo);
    return v;
}

} // namespace angle_grid

// Positive normal x >= 2^20. Index modulo 1024, remainder in units
// of pi/512 or pi/1024 for tangent. Only used in the first pass.
struct TableFraction {
    unsigned index;
    backend::math::Split<double> fraction;
};
template <bool HalfStep = false>
[[nodiscard]] RADIX_KERNEL_INLINE TableFraction table_fraction(double x) noexcept {
    const auto bits = std::bit_cast<std::uint64_t>(x);
    const auto e = static_cast<unsigned>(bits >> 52) - 1023;
    const auto m = ((bits & 0xfffffffffffffULL) | (1ULL << 52)) << (e & 7);
    const auto& w = angle_grid::windows[e >> 3];
    std::uint64_t carry = 0;
    angle_grid::multiply_add(m, w.low, carry);
    const auto middle = angle_grid::multiply_add(m, w.middle, carry);
    const auto high = m * w.high + carry;
    constexpr int point = HalfStep ? 51 : 52;
    const auto index = ((high >> point) + ((high >> (point - 1)) & 1)) & 1023;
    // Sign-extend the high bits for a remainder in [-1/2,1/2).
    // Convert each half exactly. The second half represents an
    // absolute error, so it need not be normalized before scaling.
    constexpr int shift = 64 - point;
    const double h = static_cast<double>(static_cast<std::int64_t>(high << shift) >> shift) *
                     (HalfStep ? 0x1p-51 : 0x1p-52);
    const double l =
        static_cast<double>(static_cast<std::int64_t>(middle >> 12)) * (HalfStep ? 0x1p-103 : 0x1p-104);
    return {static_cast<unsigned>(index), {h, l}};
}

} // namespace radix::elementary::detail
