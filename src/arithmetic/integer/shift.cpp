#include <radix/arithmetic/big_int.hpp>

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace radix::arithmetic {
namespace {
using Word = std::uint32_t;
constexpr unsigned width = std::numeric_limits<Word>::digits;
} // namespace

BigInt operator<<(const BigInt& x, std::int64_t count) {
    if (count < 0) throw std::invalid_argument("negative shift count");
    if (!count || x.is_zero()) return x;
    if (std::uint64_t(count) > std::numeric_limits<std::size_t>::max() - x.bit_length())
        throw std::overflow_error("shift result is too large");

    const auto offset = std::size_t(count) / width;
    const auto bits = unsigned(count % width);
    const auto n = x.words_.size();
    const auto* src = x.words_.data();
    const bool extra = bits && (src[n - 1] >> (width - bits));
    BigInt result;
    result.negative_ = x.negative_;
    result.words_.prepare_result(n + offset + extra);
    auto* dst = result.words_.data();
    std::fill_n(dst, offset, Word{});
    dst += offset;
    if (!bits) {
        std::copy_n(src, n, dst);
    } else {
        Word carry = 0;
        for (std::size_t i = 0; i < n; ++i) {
            const auto value = (std::uint64_t{src[i]} << bits) | carry;
            dst[i] = static_cast<Word>(value);
            carry = static_cast<Word>(value >> width);
        }
        if (extra) dst[n] = carry;
    }
    return result;
}

// Accept the dividend by value so a temporary (notably a product in a
// fixed-point interval calculation) can reuse its storage in place.
BigInt operator>>(BigInt x, std::int64_t count) {
    if (count < 0) throw std::invalid_argument("negative shift count");
    if (!count || x.is_zero()) return x;
    if (std::uint64_t(count) >= x.bit_length()) return x.negative_ ? -1 : 0;
    const auto offset = std::size_t(count) / width;
    const auto bits = unsigned(count % width);
    const auto n = x.words_.size() - offset;
    auto* dst = x.words_.data();
    const auto* src = dst + offset;
    // For negative operands an inexact shift increases the magnitude.
    bool increment = false;
    if (x.negative_) {
        increment = (src[0] & ((Word(1) << bits) - 1)) != 0;
        for (std::size_t i = 0; i < offset && !increment; ++i) increment = dst[i] != 0;
    }
    if (!bits) {
        std::memmove(dst, src, n * sizeof(Word));
    } else {
        for (std::size_t i = 0; i + 1 < n; ++i) dst[i] = (src[i] >> bits) | (src[i + 1] << (width - bits));
        dst[n - 1] = src[n - 1] >> bits;
    }
    if (increment) {
        std::size_t i = 0;
        while (i < n && ++dst[i] == 0) ++i;
        increment = i == n;
    }
    x.words_.resize(n);
    if (increment)
        x.words_.push_back(1);
    else
        x.normalize();
    return x;
}

} // namespace radix::arithmetic
