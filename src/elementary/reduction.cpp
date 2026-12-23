#include "reduction.hpp"
#include <radix/core/constants.hpp>

#include <array>
#include <cmath>
#include <cstdint>

namespace radix::elementary::detail {
namespace {

// Little-endian 32-bit limbs of floor(2^1280 * 2/pi). Even the largest
// binary64 input leaves over 250 fractional bits after multiplication.
// The MPFR test suite regenerates and checks the table independently.
constexpr std::array<std::uint32_t, 40> two_over_pi{
    0x9af4361eu, 0xf0cfbc20u, 0xfc7b6babu, 0x56033046u, 0x1f8d5d08u,
    0x6bfb5fb1u, 0x8a5292eau, 0x3d0739f7u, 0xebe5f17bu, 0x7527bac7u,
    0x9e5fea2du, 0x4f463f66u, 0x27cb09b7u, 0x6d367ecfu, 0x5a0a6d1fu,
    0xef2f118bu, 0xde05980fu, 0x1ff897ffu, 0xbdf9283bu, 0x9c845f8bu,
    0x835339f4u, 0x3991d639u, 0xb45f7e41u, 0xe99c7026u, 0x2ebb4484u,
    0xe88235f5u, 0xb129a73eu, 0xfe1deb1cu, 0x09d1921cu, 0x06492eeau,
    0x424dd2e0u, 0xb7246e3au, 0xdebbc561u, 0xfe5163abu, 0x3c439041u,
    0xdb629599u, 0xf534ddc0u, 0xfc2757d1u, 0x4e441529u, 0xa2f9836eu,
};

ReducedAngle fixed_point_reduce(double x) noexcept {
    int exponent;
    const auto significand = static_cast<std::uint64_t>(std::ldexp(std::frexp(x, &exponent), 53));
    std::array<std::uint32_t, two_over_pi.size() + 2> product{};
    for (int i = 0; i < 2; ++i) {
        const auto limb = static_cast<std::uint32_t>(significand >> (32 * i));
        std::uint64_t carry = 0;
        for (std::size_t j = 0; j < two_over_pi.size(); ++j) {
            const auto v = std::uint64_t{limb} * two_over_pi[j] + product[i + j] + carry;
            product[i + j] = static_cast<std::uint32_t>(v);
            carry = v >> 32;
        }
        product[i + two_over_pi.size()] = static_cast<std::uint32_t>(carry);
    }

    const int point = static_cast<int>(two_over_pi.size()) * 32 + 53 - exponent;
    const auto bit = [&](int k) { return (product[k / 32] >> (k % 32)) & 1u; };
    const unsigned up = bit(point - 1);
    const unsigned quadrant = (bit(point) + 2 * bit(point + 1) + up) & 3u;
    if (up) {
        // Take the complement before converting to double to retain small
        // remainders near a multiple of pi/2.
        std::uint64_t carry = 1;
        for (auto& word : product) {
            carry += static_cast<std::uint32_t>(~word);
            word = static_cast<std::uint32_t>(carry);
            carry >>= 32;
        }
    }

    int top = (point - 1) / 32;
    product[top] &= 0xffffffffu >> (31 - (point - 1) % 32);
    while (top && !product[top]) --top;
    double fraction = product[top];
    for (int i = 1; i <= 2 && i <= top; ++i)
        fraction += std::ldexp(static_cast<double>(product[top - i]), -32 * i);
    fraction = std::ldexp(fraction, top * 32 - point);
    const double r = fraction * (constants::pi<double> / 2);
    return {quadrant, up ? -r : r};
}

}  // namespace

ReducedAngle reduce_angle(double x) noexcept {
    if (x <= constants::pi<double> / 4) return {0, x};
    if (x >= 0x1p20) return fixed_point_reduce(x);
    const unsigned n = static_cast<unsigned>(x * 0x1.45f306dc9c883p-1 + 0.5);
    // The leading pieces of pi/2 have only 29 significant bits. Their
    // products with n are exact in this range.
    double r = x - n * 0x1.921fb54p+0;
    r -= n * 0x1.10b4611p-30;
    r -= n * 0x1.4c4c6628b80dcp-59;
    // Cancellation near n*pi/2 can exhaust the precision of the last
    // product even for small n. Recover the remainder in fixed point.
    if (std::abs(r) < 0x1p-27) return fixed_point_reduce(x);
    return {n & 3u, r};
}

}  // namespace radix::elementary::detail
