#include "reduction.hpp"
#include "backend/trig_kernel.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#if defined(_MSC_VER) && defined(_M_X64)
#include <intrin.h>
#endif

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

inline std::uint64_t multiply_add(std::uint64_t a, std::uint64_t b, std::uint64_t& carry) noexcept {
    std::uint64_t lo, hi;
#if defined(_MSC_VER) && defined(_M_X64)
    lo = _umul128(a, b, &hi);
#elif defined(__SIZEOF_INT128__)
    const auto product = static_cast<__uint128_t>(a)*b;
    lo = static_cast<std::uint64_t>(product);
    hi = static_cast<std::uint64_t>(product >> 64);
#else
    const std::uint64_t al = static_cast<std::uint32_t>(a), ah = a >> 32;
    const std::uint64_t bl = static_cast<std::uint32_t>(b), bh = b >> 32;
    const auto p = al*bl, q = ah*bl + (p >> 32), r = al*bh + static_cast<std::uint32_t>(q);
    lo = (r << 32) | static_cast<std::uint32_t>(p);
    hi = ah*bh + (q >> 32) + (r >> 32);
#endif
    const auto v = lo + carry;
    carry = hi + (v < lo);
    return v;
}

}  // namespace

TableFraction table_fraction(double x) noexcept {
    const auto bits = std::bit_cast<std::uint64_t>(x);
    const int exponent = static_cast<int>(bits >> 52) - 1022;
    const auto m = (bits & 0xfffffffffffffULL) | (1ULL << 52);
    const int original = 1280 + 53 - exponent - 8;
    const int skip = (original-176)/64;
    const int point = original - skip*64;  // 176..239
    // The omitted low product is less than 2^-123 in table units.
    // Above the window all bits are multiples of the full period.
    std::uint64_t p[4], carry = 0;
    for (int i = 0; i < 4; ++i) p[i] = multiply_add(m, packed[skip+i], carry);
    const auto slice = [&](int start) {
        const int i = start/64, s = start%64;
        return s ? (p[i] >> s) | (p[i+1] << (64-s)) : p[i];
    };
    const auto top = slice(point-64);
    const auto low = slice(point-128);
    const auto index = static_cast<unsigned>((slice(point-54) >> 54) + (top >> 63));
    // Interpret the fraction in [-1/2,1/2) before conversion. Keep 96
    // fractional bits including the low bits of a negative remainder.
    const double h = static_cast<std::int32_t>(top >> 32) * 0x1p-32;
    const double l = static_cast<std::uint32_t>(top) * 0x1p-64;
    const auto t = backend::math::fast_sum(h, l);
    const auto f = backend::math::sum(t.hi, t.lo + static_cast<std::uint32_t>(low >> 32)*0x1p-96);
    return {index & 1023u, f};
}

ReducedAngle fixed_point_reduce(double x) noexcept {
    // The caller passes a positive finite normal x > 1. Only the quadrant
    // and the fraction of x*(2/pi) are needed. Omitted high words are
    // multiples of 4, omitted low words contribute less than 2^-267.
    const auto bits = std::bit_cast<std::uint64_t>(x);
    const int exponent = static_cast<int>(bits >> 52) - 1022;
    const auto significand = (bits & 0xfffffffffffffULL) | (1ULL << 52);
    constexpr int retained = 320;
    constexpr int table_bits = static_cast<int>(two_over_pi.size()) * 32;
    const int original = table_bits + 53 - exponent;
    const int skip = std::max(0, original - retained) / 32;
    const int point = original - 32 * skip;  // 309..351, plus two quadrant bits
    std::array<std::uint32_t, retained/32 + 2> product{};
    for (int i = 0; i < 2; ++i) {
        const auto limb = static_cast<std::uint32_t>(significand >> (32 * i));
        std::uint64_t carry = 0;
        const int count = std::min(static_cast<int>(two_over_pi.size()) - skip,
                                   static_cast<int>(product.size()) - i);
        for (int j = 0; j < count; ++j) {
            const auto v = std::uint64_t{limb} * two_over_pi[skip + j] + product[i + j] + carry;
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

}  // namespace radix::elementary::detail
