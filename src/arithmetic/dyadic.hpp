#pragma once

#include <radix/arithmetic/big_int.hpp>
#include <radix/core/types.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace radix::arithmetic::detail {

inline BigInt power_of_two(std::size_t k) {
    return BigInt{1} << static_cast<std::int64_t>(k);
}

inline std::uint64_t as_uint(const BigInt& x) {
    return x.to_integer<std::uint64_t>().value();
}

struct Dyadic {
    int exponent;
    std::uint64_t mantissa;
    explicit Dyadic(double x) {
        mantissa = static_cast<std::uint64_t>(std::ldexp(std::frexp(x, &exponent), 53));
        exponent -= 53;
    }
};

// Round the nonnegative quantity x * 2^-p to nearest, ties to even.
// Choose the subnormal grid before rounding to avoid double rounding.
template<Real T = double>
T nearest(const BigInt& x, std::size_t p) {
    using Limits = std::numeric_limits<T>;
    constexpr std::size_t precision = Limits::digits;
    constexpr std::size_t scale = Limits::digits - Limits::min_exponent;
    if (x.is_zero()) return T{0};
    const auto length = x.bit_length();
    if (length > p + Limits::max_exponent) return Limits::infinity();
    const auto bits = std::max(length > precision ? length - precision : 0,
                               p > scale ? p - scale : 0);
    // Keep one guard bit. Only an even significand with this bit
    // set needs the discarded tail to distinguish a tie from a carry.
    std::uint64_t n;
    if (bits) {
        const auto shift = static_cast<std::int64_t>(bits - 1);
        const auto guard = as_uint(x >> shift);
        n = guard >> 1;
        if ((guard & 1) && ((n & 1) || (BigInt(guard) << shift) != x)) ++n;
    } else {
        n = as_uint(x);
    }
    const int exponent = bits < p ? -static_cast<int>(p - bits) : static_cast<int>(bits - p);
    return std::ldexp(static_cast<T>(n), exponent);
}

}  // namespace radix::arithmetic::detail
