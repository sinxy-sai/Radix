#pragma once

#include <radix/arithmetic/big_int.hpp>
#include <radix/core/types.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>

namespace radix::arithmetic::detail {

inline BigInt power_of_two(std::size_t k) {
    std::string bytes(k / 8 + 1, '\0');
    bytes.back() = static_cast<char>(1u << (k % 8));
    return BigInt::from_bytes(bytes);
}

inline std::uint64_t as_uint(const BigInt& x) {
    const auto bytes = x.magnitude_bytes();
    std::uint64_t n = 0;
    for (auto i = bytes.size(); i-- > 0;) n = (n << 8) | static_cast<unsigned char>(bytes[i]);
    return n;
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
    const auto step = power_of_two(bits);
    auto [q, rem] = x.divmod(step);
    auto n = as_uint(q);
    const auto twice = rem + rem;
    if (twice > step || (twice == step && (n & 1))) ++n;
    const int exponent = bits < p ? -static_cast<int>(p - bits) : static_cast<int>(bits - p);
    return std::ldexp(static_cast<T>(n), exponent);
}

}  // namespace radix::arithmetic::detail
