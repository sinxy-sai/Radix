#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(_M_X64) || defined(__x86_64__)
#include <immintrin.h>
#ifdef _MSC_VER
#include <intrin.h>
#endif
#endif

namespace radix::arithmetic::detail::words {

using Wide = std::uint64_t;
using Digit = std::uint32_t;

#if defined(_M_X64) || defined(__x86_64__)
// Pairs of little-endian digits can be loaded without type punning or
// extra alignment. The scalar tail never reads past the active words.
using Pair = unsigned long long;
inline Pair read_pair(const Digit* p) noexcept {
    Pair v;
    std::memcpy(&v, p, sizeof v);
    return v;
}
inline void write_pair(Digit* p, Pair v) noexcept { std::memcpy(p, &v, sizeof v); }
#endif

// Compute left +/- right. Output may alias either input. Extend a
// pending carry only until it is absorbed, then copy any untouched words.
template<bool Subtract>
bool combine_words(Digit* out, const Digit* left, std::size_t n,
                   const Digit* right, std::size_t m) noexcept {
    std::size_t i = 0;
    unsigned char carry = 0;
#if defined(_M_X64) || defined(__x86_64__)
    const auto step = [&](std::size_t at, unsigned char in) {
        Pair v;
        const auto x = read_pair(left + at), y = read_pair(right + at);
        const auto next = Subtract ? _subborrow_u64(in, x, y, &v) : _addcarry_u64(in, x, y, &v);
        write_pair(out + at, v);
        return next;
    };
    // Two adjacent digits share the hardware carry flag without
    // materializing it across a loop branch.
    for (; i + 3 < m; i += 4) carry = step(i + 2, step(i, carry));
    if (i + 1 < m) {
        carry = step(i, carry);
        i += 2;
    }
#endif
    for (; i < m; ++i) {
        const Wide operand = Wide{right[i]} + carry;
        const Wide v = Subtract ? Wide{left[i]} - operand : Wide{left[i]} + operand;
        carry = static_cast<unsigned char>(v >> (Subtract ? 63 : 32));
        out[i] = static_cast<Digit>(v);
    }
    for (; carry && i < n; ++i) {
        const auto a = left[i];
        out[i] = Subtract ? a - 1 : a + 1;
        carry = Subtract ? a == 0 : out[i] == 0;
    }
    if (out != left && i < n) std::copy_n(left + i, n - i, out + i);
    return carry != 0;
}

#if defined(_M_X64) || (defined(__x86_64__) && defined(__SIZEOF_INT128__))
// The product plus the previous digit and carry is at most 2^128-1.
inline Pair multiply_add_pair(Pair x, Pair y, Pair prior, Pair& carry) noexcept {
#ifdef _MSC_VER
    Pair upper, lower = _umul128(x, y, &upper);
    upper += _addcarry_u64(0, lower, prior, &lower);
    upper += _addcarry_u64(0, lower, carry, &lower);
    carry = upper;
    return lower;
#else
    const auto v = static_cast<__uint128_t>(x) * y + prior + carry;
    carry = static_cast<Pair>(v >> 64);
    return static_cast<Pair>(v);
#endif
}

inline Pair divide_high(Pair hi, Pair lo, Pair d, Pair& r) noexcept {
#ifdef _MSC_VER
    return _udiv128(hi, lo, d, &r);
#else
    const auto v = (static_cast<__uint128_t>(hi) << 64) | lo;
    r = static_cast<Pair>(v % d);
    return static_cast<Pair>(v / d);
#endif
}

#endif

} // namespace radix::arithmetic::detail::words
