#pragma once

#include <cstdint>
#include <utility>
#if defined(_MSC_VER) && defined(_M_X64)
#include <intrin.h>
#endif

namespace radix::numeric::wide {

using Word = std::uint64_t;
struct Product {
    Word low, high;
};

inline Product multiply(Word a, Word b) noexcept {
#if defined(_MSC_VER) && defined(_M_X64)
    Word high;
    const Word low = _umul128(a, b, &high);
    return {low, high};
#elif defined(__SIZEOF_INT128__)
    const auto value = static_cast<__uint128_t>(a) * b;
    return {static_cast<Word>(value), static_cast<Word>(value >> 64)};
#else
    constexpr Word mask = 0xffffffffu;
    const Word a0 = a & mask, a1 = a >> 32, b0 = b & mask, b1 = b >> 32;
    const Word p = a0 * b0;
    const Word q = a1 * b0 + (p >> 32);
    const Word r = a0 * b1 + (q & mask);
    return {(p & mask) | (r << 32), a1 * b1 + (q >> 32) + (r >> 32)};
#endif
}

// high < divisor, so both the quotient and remainder fit in one word.
inline std::pair<Word, Word> divide(Word high, Word low, Word divisor) noexcept {
#if defined(_MSC_VER) && defined(_M_X64)
    Word remainder;
    const auto quotient = _udiv128(high, low, divisor, &remainder);
    return {quotient, remainder};
#elif defined(__SIZEOF_INT128__)
    const auto n = (static_cast<__uint128_t>(high) << 64) | low;
    return {static_cast<Word>(n / divisor), static_cast<Word>(n % divisor)};
#else
    Word q = 0;
    for (int i = 63; i >= 0; --i) {
        const bool carry = high >> 63;
        high = (high << 1) | ((low >> i) & 1);
        q <<= 1;
        if (carry || high >= divisor) {
            high -= divisor;
            ++q;
        }
    }
    return {q, high};
#endif
}

} // namespace radix::numeric::wide
