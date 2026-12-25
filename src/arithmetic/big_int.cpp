#include <radix/arithmetic/big_int.hpp>
#include <radix/core/error.hpp>

#include <algorithm>
#include <bit>
#include <stdexcept>

namespace radix::arithmetic {

using Wide = std::uint64_t;

void BigInt::normalize() noexcept {
    while (!words_.empty() && !words_.back()) words_.pop_back();
    if (is_zero()) negative_ = false;
}

std::size_t BigInt::bit_length() const noexcept {
    return is_zero() ? 0 : (words_.size() - 1) * 32 + std::bit_width(words_.back());
}

BigInt BigInt::from_bytes(std::string_view bytes, bool negative) {
    BigInt n;
    n.words_.resize(bytes.size() / 4 + (bytes.size() % 4 != 0));
    for (std::size_t i = 0; i < bytes.size(); ++i)
        n.words_[i / 4] |= Word{static_cast<unsigned char>(bytes[i])} << (8 * (i % 4));
    n.negative_ = negative;
    n.normalize();
    return n;
}

std::string BigInt::magnitude_bytes() const {
    std::string bytes((bit_length() + 7) / 8, '\0');
    for (std::size_t i = 0; i < bytes.size(); ++i)
        bytes[i] = static_cast<char>(words_[i / 4] >> (8 * (i % 4)));
    return bytes;
}

void BigInt::multiply_add(Word factor, Word term) {
    Wide carry = term;
    for (auto& word : words_) {
        const Wide v = Wide{word} * factor + carry;
        word = static_cast<Word>(v);
        carry = v >> 32;
    }
    if (carry) words_.push_back(static_cast<Word>(carry));
}

BigInt::BigInt(std::string_view text) {
    const bool minus = text.starts_with('-');
    if (minus || text.starts_with('+')) text.remove_prefix(1);
    if (text.empty()) throw std::invalid_argument("expected decimal digits");
    while (!text.empty()) {
        const auto count = std::min<std::size_t>(9, text.size());
        Word factor = 1, block = 0;
        for (char c : text.substr(0, count)) {
            if (c < '0' || c > '9') throw std::invalid_argument("invalid decimal integer");
            block = block * 10 + (c - '0');
            factor *= 10;
        }
        multiply_add(factor, block);
        text.remove_prefix(count);
    }
    negative_ = minus && !is_zero();
}

BigInt::Word BigInt::divide_word(Word divisor) {
    Wide rem = 0;
    for (auto i = words_.size(); i-- > 0;) {
        const Wide v = (rem << 32) | words_[i];
        words_[i] = static_cast<Word>(v / divisor);
        rem = v % divisor;
    }
    normalize();
    return static_cast<Word>(rem);
}

std::string BigInt::to_string() const {
    if (is_zero()) return "0";
    BigInt temp(*this);
    std::vector<Word> chunks;
    while (!temp.is_zero()) chunks.push_back(temp.divide_word(1000000000));
    std::string text = negative_ ? "-" : "";
    text += std::to_string(chunks.back());
    for (auto i = chunks.size() - 1; i-- > 0;) {
        const auto s = std::to_string(chunks[i]);
        text.append(9 - s.size(), '0');
        text += s;
    }
    return text;
}

int BigInt::compare_magnitude(const BigInt& b) const noexcept {
    if (words_.size() != b.words_.size()) return words_.size() < b.words_.size() ? -1 : 1;
    for (auto i = words_.size(); i-- > 0;)
        if (words_[i] != b.words_[i]) return words_[i] < b.words_[i] ? -1 : 1;
    return 0;
}

std::strong_ordering BigInt::operator<=>(const BigInt& other) const noexcept {
    if (negative_ != other.negative_) return negative_ ? std::strong_ordering::less
                                                      : std::strong_ordering::greater;
    const int cmp = compare_magnitude(other);
    return negative_ ? 0 <=> cmp : cmp <=> 0;
}

BigInt BigInt::operator-() const {
    BigInt result(*this);
    if (!is_zero()) result.negative_ = !negative_;
    return result;
}

// Requires |*this| >= |b|. Unsigned subtraction wraps to the low 32 bits.
void BigInt::subtract_magnitude(const BigInt& b) noexcept {
    Wide borrow = 0;
    for (std::size_t i = 0; i < b.words_.size() || borrow; ++i) {
        const Wide term = borrow + (i < b.words_.size() ? b.words_[i] : 0u);
        borrow = words_[i] < term;
        words_[i] = static_cast<Word>(words_[i] - term);
    }
    normalize();
}

BigInt BigInt::combine(const BigInt& a, const BigInt& b, bool subtract) {
    const bool reverse = a.compare_magnitude(b) < 0;
    const auto& large = reverse ? b : a;
    const auto& small = reverse ? a : b;
    BigInt result(large);
    if (reverse && subtract) result.negative_ = !result.negative_;
    if ((a.negative_ != b.negative_) != subtract) {
        result.subtract_magnitude(small);
        return result;
    }
    Wide carry = 0;
    std::size_t i = 0;
    for (; i < small.words_.size(); ++i) {
        const Wide sum = carry + result.words_[i] + small.words_[i];
        result.words_[i] = static_cast<Word>(sum);
        carry = sum >> 32;
    }
    for (; carry && i < result.words_.size(); ++i) carry = ++result.words_[i] == 0;
    if (carry) result.words_.push_back(1);
    return result;
}

BigInt operator+(const BigInt& a, const BigInt& b) { return BigInt::combine(a, b, false); }
BigInt operator-(const BigInt& a, const BigInt& b) { return BigInt::combine(a, b, true); }

BigInt operator*(const BigInt& a, const BigInt& b) {
    if (a.is_zero() || b.is_zero()) return {};
    if (a.words_.size() > b.words_.size()) return b * a;
    BigInt result;
    result.words_.resize(a.words_.size() + b.words_.size());
    for (std::size_t i = 0; i < a.words_.size(); ++i) {
        Wide carry = 0;
        for (std::size_t j = 0; j < b.words_.size(); ++j) {
            // (2^32-1)^2 plus one word and carry fits exactly in 64 bits.
            const Wide v = Wide{a.words_[i]} * b.words_[j] + result.words_[i + j] + carry;
            result.words_[i + j] = static_cast<BigInt::Word>(v);
            carry = v >> 32;
        }
        result.words_[i + b.words_.size()] = static_cast<BigInt::Word>(carry);
    }
    result.negative_ = a.negative_ != b.negative_;
    result.normalize();
    return result;
}

std::pair<BigInt, BigInt> BigInt::divmod(const BigInt& divisor) const {
    if (divisor.is_zero()) throw DivisionByZero("integer division by zero");
    if (compare_magnitude(divisor) < 0) return {BigInt{}, *this};
    BigInt quotient, remainder;
    if (divisor.words_.size() == 1) {
        quotient = *this;
        remainder = quotient.divide_word(divisor.words_[0]);
    } else {
        // Normalized long division (Knuth D). Estimate one base-2^32
        // digit from two leading words, then subtract its full product.
        const std::size_t m = words_.size(), n = divisor.words_.size();
        const auto shift = std::countl_zero(divisor.words_.back());
        const auto normalize_into = [shift](const auto& src, Word* dst) {
            Wide carry = 0;
            for (std::size_t i = 0; i < src.size(); ++i) {
                const Wide x = (Wide{src[i]} << shift) | carry;
                dst[i] = static_cast<Word>(x);
                carry = x >> 32;
            }
            return static_cast<Word>(carry);
        };
        remainder.words_.resize(m + 1);
        Word* u = remainder.words_.data();
        u[m] = normalize_into(words_, u);
        decltype(words_) v(n);
        normalize_into(divisor.words_, v.data());
        quotient.words_.resize(m - n + 1);
        constexpr Wide radix = Wide{1} << 32;
        const Wide top = v[n - 1];
        for (auto j = m - n + 1; j-- > 0;) {
            const Wide leading = (Wide{u[j + n]} << 32) | u[j + n - 1];
            Wide q = u[j + n] == top ? radix - 1 : leading / top;
            Wide r = leading - q * top;
            while (r < radix && q * v[n - 2] > (r << 32) + u[j + n - 2]) {
                --q;
                r += top;
            }
            Wide borrow = 0;
            for (std::size_t i = 0; i < n; ++i) {
                const Wide product = q * v[i] + borrow;
                const Word low = static_cast<Word>(product);
                borrow = (product >> 32) + (u[j + i] < low);
                u[j + i] -= low;
            }
            // The second-word test leaves at most a one-digit overestimate.
            if (u[j + n] < borrow) {
                --q;
                Wide carry = 0;
                for (std::size_t i = 0; i < n; ++i) {
                    const Wide sum = carry + u[j + i] + v[i];
                    u[j + i] = static_cast<Word>(sum);
                    carry = sum >> 32;
                }
            }
            quotient.words_[j] = static_cast<Word>(q);
        }
        u[n] = 0;
        if (shift) {
            for (std::size_t i = 0; i < n; ++i)
                u[i] = (u[i] >> shift) | (u[i + 1] << (32 - shift));
        }
        remainder.words_.resize(n);
        remainder.normalize();
        quotient.normalize();
    }
    quotient.negative_ = negative_ != divisor.negative_;
    remainder.negative_ = negative_ && !remainder.is_zero();
    return {std::move(quotient), std::move(remainder)};
}

}  // namespace radix::arithmetic
