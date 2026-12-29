#pragma once

#include <radix/arithmetic/detail/magnitude.hpp>

#include <compare>
#include <concepts>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

namespace radix::arithmetic {

namespace detail {
struct IntegerDivision;
}  // namespace detail

// Signed magnitude, least significant 32-bit word first. Zero has no words.
class BigInt {
public:
    BigInt() = default;
    template<std::integral I> requires (sizeof(I) <= sizeof(std::uint64_t))
    BigInt(I value) {
        if constexpr (std::is_signed_v<I>) negative_ = value < 0;
        auto magnitude = static_cast<std::uint64_t>(value);
        if (negative_) magnitude = 0 - magnitude;
        if (magnitude) words_.push_back(static_cast<std::uint32_t>(magnitude));
        if (magnitude >> 32) words_.push_back(static_cast<std::uint32_t>(magnitude >> 32));
    }
    explicit BigInt(std::string_view decimal);
    BigInt(const BigInt&) = default;
    BigInt(BigInt&& other) noexcept
        : words_(std::move(other.words_)), negative_(std::exchange(other.negative_, false)) {}
    BigInt& operator=(BigInt other) noexcept {
        words_.swap(other.words_);
        std::swap(negative_, other.negative_);
        return *this;
    }

    // Unsigned magnitude as little-endian bytes, independent of host byte order.
    [[nodiscard]] static BigInt from_bytes(std::string_view bytes, bool negative = false);
    [[nodiscard]] std::string magnitude_bytes() const;
    // An out-of-range value never wraps, including a negative value
    // requested as unsigned. The minimum signed integer is representable.
    template<std::integral I>
        requires (sizeof(I) <= sizeof(std::uint64_t) && !std::same_as<std::remove_cv_t<I>, bool>)
    [[nodiscard]] std::optional<I> to_integer() const noexcept {
        if (words_.size() > 2) return std::nullopt;
        // Magnitude keeps inactive inline words zeroed.
        const auto magnitude = (std::uint64_t{words_[1]} << 32) | words_[0];
        constexpr auto limit = static_cast<std::uint64_t>(std::numeric_limits<I>::max());
        if (negative_) {
            if constexpr (std::is_signed_v<I>) {
                if (magnitude == limit + 1) return std::numeric_limits<I>::min();
                if (magnitude <= limit) return static_cast<I>(-static_cast<I>(magnitude));
            }
            return std::nullopt;
        }
        if (magnitude > limit) return std::nullopt;
        return static_cast<I>(magnitude);
    }

    [[nodiscard]] std::string to_string() const;
    [[nodiscard]] bool negative() const noexcept { return negative_; }
    [[nodiscard]] bool is_zero() const noexcept { return words_.empty(); }
    [[nodiscard]] std::size_t bit_length() const noexcept;
    [[nodiscard]] BigInt operator-() const;
    [[nodiscard]] bool operator==(const BigInt&) const noexcept = default;
    [[nodiscard]] std::strong_ordering operator<=>(const BigInt& other) const noexcept {
        if (negative_ != other.negative_) return other.negative_ <=> negative_;
        const int cmp = compare_magnitude(other);
        return negative_ ? 0 <=> cmp : cmp <=> 0;
    }
    friend BigInt operator+(const BigInt& a, const BigInt& b) { return BigInt(a, b, false); }
    friend BigInt operator-(const BigInt& a, const BigInt& b) { return BigInt(a, b, true); }
    friend BigInt operator*(const BigInt&, const BigInt&);
    // Counts must be nonnegative. Right shift rounds toward negative
    // infinity, including when all magnitude bits have been discarded.
    friend BigInt operator<<(const BigInt&, std::int64_t count);
    friend BigInt operator>>(BigInt, std::int64_t count);
    // The C++ quotient truncates toward zero. The remainder has the dividend's sign.
    [[nodiscard]] std::pair<BigInt, BigInt> divmod(const BigInt& divisor) const;
    friend BigInt operator/(const BigInt& a, const BigInt& b) { return a.divmod(b).first; }
    friend BigInt operator%(const BigInt& a, const BigInt& b) { return a.divide(b, false).second; }

private:
    using Word = std::uint32_t;
    detail::Magnitude words_;
    bool negative_ = false;
    void normalize() noexcept {
        words_.normalize();
        if (is_zero()) negative_ = false;
    }
    int compare_magnitude(const BigInt& other) const noexcept;
    BigInt(const BigInt& a, const BigInt& b, bool subtract);
    friend struct detail::IntegerDivision;
    std::pair<BigInt, BigInt> divide(const BigInt& divisor, bool keep_quotient) const;
    Word divide_word(Word divisor);
};

}  // namespace radix::arithmetic
