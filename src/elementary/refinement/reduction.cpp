#include "reduction.hpp"
#include "angle_window.hpp"
#include "core/numeric/ln2_quadrants.hpp"
#include "elementary/kernels/trig_kernel.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>

namespace radix::elementary::detail {
namespace {

// Little-endian 32-bit limbs of RN(2^1280 * 2/pi). Even the largest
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

// Two zero limbs allow reading a window across the upper table edge.
constexpr auto packed = [] {
    std::array<std::uint64_t, 22> a{};
    for (int i = 0; i < 20; ++i)
        a[i] = two_over_pi[2*i] | (std::uint64_t{two_over_pi[2*i+1]} << 32);
    return a;
}();

}  // namespace

namespace angle_grid {

// Eight consecutive exponents share a window of 2/pi. Shift the
// exact significand by the remaining 0..7 bits before multiplying.
// Word 2 holds the index in its upper bits and 52 fractional bits.
// With the point at bit 180, truncating a window changes the product
// by < 2^(53+7-180) in table units. Higher words span whole periods.
constinit const std::array<Window, 128> windows = [] {
    std::array<Window, 128> result{};
    for (int i = 0; i < 128; ++i) {
        // x = m * 2^(8*i-52). Convert to multiples of pi/512.
        const int first = 1280 + 52 - 8 - 180 - 8*i;
        const auto word = [first](int offset) {
            const int j = first / 64 + offset, s = first % 64;
            return s ? (packed[j] >> s) | (packed[j+1] << (64-s)) : packed[j];
        };
        result[i] = {word(0), word(1), word(2)};
    }
    return result;
}();

}  // namespace angle_grid

template <const auto& Table> static ReducedAngle reduce_product(double x) noexcept {
    // The caller passes a positive finite normal x > 1. Only the quadrant
    // and the fraction of x*Table are needed. Omitted high words are
    // multiples of 4, omitted low words contribute less than 2^-267.
    const auto bits = std::bit_cast<std::uint64_t>(x);
    const int exponent = static_cast<int>(bits >> 52) - 1022;
    const auto significand = (bits & 0xfffffffffffffULL) | (1ULL << 52);
    constexpr int retained = 320;
    constexpr int table_bits = static_cast<int>(Table.size()) * 32;
    const int original = table_bits + 53 - exponent;
    const int skip = std::max(0, original - retained) / 32;
    const int point = original - 32 * skip;  // 309..351, plus two quadrant bits
    std::array<std::uint32_t, retained/32 + 2> product{};
    for (int i = 0; i < 2; ++i) {
        const auto limb = static_cast<std::uint32_t>(significand >> (32 * i));
        std::uint64_t carry = 0;
        const int count = std::min(static_cast<int>(Table.size()) - skip,
                                   static_cast<int>(product.size()) - i);
        for (int j = 0; j < count; ++j) {
            const auto v = std::uint64_t{limb} * Table[skip + j] + product[i + j] + carry;
            product[i + j] = static_cast<std::uint32_t>(v);
            carry = v >> 32;
        }
        if (i + count < static_cast<int>(product.size()))
            product[i + count] = static_cast<std::uint32_t>(carry);
    }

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
    // Combine four limbs before scaling. Even if only one bit of the top
    // limb is set, at least 97 bits of the fraction participate.
    const auto limb = [&](int i) { return i <= top ? static_cast<double>(product[top-i]) : 0.; };
    auto f = backend::math::sum(limb(0), limb(1)*0x1p-32);
    f = backend::math::fast_sum(f.hi, f.lo + (limb(2)*0x1p-64 + limb(3)*0x1p-96));
    const int shift = top * 32 - point;
    const auto scale = std::bit_cast<double>((std::uint64_t{up} << 63)
                          | (static_cast<std::uint64_t>(1023 + shift) << 52));
    f.hi *= scale;
    f.lo *= scale;
    return {quadrant, backend::math::multiply(f, {backend::math::half_pi, backend::math::half_pi_low})};
}

ReducedAngle fixed_point_reduce(double x) noexcept {
    return reduce_product<two_over_pi>(x);
}

ReducedAngle fixed_point_ln2(double x) noexcept {
    return reduce_product<numeric::ln2_quadrants>(x);
}

}  // namespace radix::elementary::detail
