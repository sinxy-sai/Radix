#pragma once

#include <radix/core/memory.hpp>

#include <compare>
#include <concepts>
#include <cstdint>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace radix::arithmetic {

namespace detail {
struct IntegerDivision;

// Short-lived magnitudes share Buffer's bounded allocation cache. The
// standard vector still owns its storage and handles growth and moves.
template<class T>
struct LimbAllocator {
    using value_type = T;
    LimbAllocator() = default;
    template<class U> LimbAllocator(const LimbAllocator<U>&) noexcept {}
    bool operator==(const LimbAllocator&) const noexcept = default;

    T* allocate(std::size_t count) {
        if (count <= memory::alignment / sizeof(T))
            return static_cast<T*>(memory::detail::acquire_small());
        return static_cast<T*>(memory::detail::allocate_bytes(memory::checked_product(count, sizeof(T))));
    }

    void deallocate(T* p, std::size_t count) noexcept {
        if (count <= memory::alignment / sizeof(T)) memory::detail::release_small(p);
        else memory::detail::release_bytes(p, count * sizeof(T));
    }
};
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
    friend BigInt operator+(const BigInt&, const BigInt&);
    friend BigInt operator-(const BigInt&, const BigInt&);
    friend BigInt operator*(const BigInt&, const BigInt&);
    // The C++ quotient truncates toward zero. The remainder has the dividend's sign.
    [[nodiscard]] std::pair<BigInt, BigInt> divmod(const BigInt& divisor) const;
    friend BigInt operator/(const BigInt& a, const BigInt& b) { return a.divmod(b).first; }
    friend BigInt operator%(const BigInt& a, const BigInt& b) { return a.divide(b, false).second; }

private:
    using Word = std::uint32_t;
    std::vector<Word, detail::LimbAllocator<Word>> words_;
    bool negative_ = false;
    void normalize() noexcept;
    int compare_magnitude(const BigInt& other) const noexcept;
    static BigInt combine(const BigInt& a, const BigInt& b, bool subtract);
    friend struct detail::IntegerDivision;
    std::pair<BigInt, BigInt> divide(const BigInt& divisor, bool keep_quotient) const;
    void multiply_add(Word factor, Word term);
    Word divide_word(Word divisor);
};

}  // namespace radix::arithmetic
