#pragma once

#include "wide.hpp"
#include <radix/core/types.hpp>
#include <algorithm>
#include <bit>
#include <optional>
#include <type_traits>

namespace radix::numeric::fixed {

using Word = std::uint64_t;

using wide::multiply;
using wide::Product;

// Unsigned 64-bit window, with zero extension at either end.
template <class Words> Word window(const Words& x, int start) noexcept {
    if (start < 0) return start <= -64 ? 0 : x[0] << -start;
    const auto i = static_cast<unsigned>(start) / 64;
    if (i >= x.size()) return 0;
    const auto r = start % 64;
    const Word low = x[i] >> r;
    return r && i + 1 < x.size() ? low | (x[i + 1] << (64 - r)) : low;
}

// Compare a/b with (q+1/2)*2^unit. Scan from the low end to
// propagate the product carry. The highest differing word wins.
template <class Words> int compare_midpoint(const Words& a, const Words& b, Word q, int unit) noexcept {
    const int left = std::max(0, 1 - unit), right = std::max(0, unit - 1);
    const int end = 64 * static_cast<int>(a.size()) + std::max(left, right) + 64;
    Word carry = 0;
    int result = 0;
    for (int k = 0; k < end; k += 64) {
        const auto av = window(a, k - left);
        const auto p = multiply(window(b, k - right), 2 * q + 1);
        const Word bv = p.low + carry;
        carry = p.high + (bv < p.low);
        if (av != bv) result = av < bv ? -1 : 1;
    }
    return result;
}

template <Real T> using UInt = std::conditional_t<std::same_as<T, float>, std::uint32_t, std::uint64_t>;

// Round a nonnegative fixed-point integer divided by 2^shift to nearest,
// ties to even. The caller has left at most one significand of high bits.
template <class Words> Word leading(const Words& value, unsigned shift) noexcept {
    if (!shift) return value.front();
    const auto index = shift / 64, r = shift % 64;
    Word kept = value[index] >> r;
    if (r && index + 1 < value.size()) kept |= value[index + 1] << (64 - r);
    const auto guard_index = (shift - 1) / 64;
    const Word guard = Word{1} << ((shift - 1) % 64);
    if (value[guard_index] & guard) {
        Word sticky = value[guard_index] & (guard - 1);
        for (unsigned i = 0; i < guard_index; ++i) sticky |= value[i];
        if (sticky || (kept & 1)) ++kept;
    }
    return kept;
}

template <Real T> struct Parts {
    static constexpr unsigned fraction = std::numeric_limits<T>::digits - 1;
    static constexpr UInt<T> hidden = UInt<T>{1} << fraction;
    static constexpr UInt<T> sign = UInt<T>{1} << (sizeof(T) * 8 - 1);

    UInt<T> raw;
    unsigned exponent;
    explicit Parts(T x) noexcept
        : raw(std::bit_cast<UInt<T>>(x)), exponent(static_cast<unsigned>((raw & ~sign) >> fraction)) {}
    Word significand() const noexcept { return (raw & (hidden - 1)) | (exponent ? hidden : 0); }
    unsigned offset() const noexcept { return exponent ? exponent - 1 : 0; }
    bool special() const noexcept { return exponent == (sign >> fraction) - 1; }
};

template <Real T, class Words>
T rounded_units(const Words& magnitude, unsigned length, bool negative, unsigned base = 0) noexcept {
    using Limits = std::numeric_limits<T>;
    constexpr unsigned scale = Limits::digits - Limits::min_exponent;
    if (!length) return T{};
    if (length < scale) return negative ? -T{} : T{};
    if (length > 2 * scale + Limits::max_exponent) return negative ? -Limits::infinity() : Limits::infinity();

    // Round once on the target lattice, including subnormals. The hidden
    // leading bit supplies the first unit of exponent in the IEEE encoding.
    const auto shift = std::max(length, scale + Limits::digits) - Limits::digits;
    const auto kept = shift >= base ? leading(magnitude, shift - base) : magnitude[0] << (base - shift);
    const auto exponent = static_cast<UInt<T>>(shift - scale) << Parts<T>::fraction;
    const auto encoded = static_cast<UInt<T>>(kept) + exponent;
    return std::bit_cast<T>(static_cast<UInt<T>>(encoded | (negative ? Parts<T>::sign : 0)));
}

// The magnitude arrays contain na and nb active bits. Their units
// differ by a factor 2^offset. A shortened array must retain the
// exact leading word, and cannot decide a close midpoint on its own.
template <Real T, class Words>
std::optional<T> quotient(const Words& a, const Words& b, int na, int nb, bool negative, int offset = 0,
                          bool complete = true) noexcept {
    using Limits = std::numeric_limits<T>;
    if (!na) return T{};
    const auto signed_value = [negative](T v) { return negative ? -v : v; };
    constexpr int least = Limits::min_exponent - Limits::digits;
    const int exponent = na - nb + offset;
    if (exponent > Limits::max_exponent) return signed_value(Limits::infinity());
    if (exponent < least - 1) return signed_value(T{});

    // Only the leading 64 bits are needed unless the quotient
    // is close to a rounding midpoint. The exact ratio is
    // 2^exponent * (u+du)/(v+dv) with 0 <= du,dv < 1.
    const auto u = window(a, na - 64), v = window(b, nb - 64);
    // If u==v, the true ratio is within 2^-63 of a power of two.
    // Either binade rounds to that power, except at half a subnormal.
    const int binade = exponent - (u < v);
    if (binade >= Limits::max_exponent) return signed_value(Limits::infinity());
    if (binade < least - 1) return signed_value(T{});
    const int unit = std::max(least, binade + 1 - Limits::digits);
    const int shift = exponent - unit;
    Word q = 0;
    int midpoint = 0;
    if (shift >= 0) {
        // 0 <= shift <= digits, so the high half is less than v.
        const auto [whole, rem] = wide::divide(shift ? u >> (64 - shift) : 0, u << shift, v);
        q = whole;
        // Compare rem with v/2. The omitted contribution is
        // du*2^shift - dv*(q+1/2). Include truncation of v/2.
        const auto half = v >> 1;
        const auto margin = (Word{1} << shift) + q + 2;
        if (rem > half + margin) midpoint = 1;
        if (rem < half - margin) midpoint = -1;
    }
    if (!midpoint) {
        if (!complete) return {};
        midpoint = compare_midpoint(a, b, q, unit - offset);
    }
    if (midpoint > 0 || (midpoint == 0 && (q & 1))) ++q;
    return signed_value(std::scalbn(static_cast<T>(q), unit));
}

} // namespace radix::numeric::fixed
