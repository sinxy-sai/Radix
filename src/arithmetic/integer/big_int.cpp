#include <radix/arithmetic/big_int.hpp>
#include "words.hpp"
#include <bit>

namespace radix::arithmetic {

using namespace detail::words;

std::size_t BigInt::bit_length() const noexcept {
    return is_zero() ? 0 : (words_.size() - 1) * 32 + std::bit_width(words_.back());
}

int BigInt::compare_magnitude(const BigInt& b) const noexcept {
    if (words_.size() != b.words_.size()) return words_.size() < b.words_.size() ? -1 : 1;
    for (auto i = words_.size(); i-- > 0;)
        if (words_[i] != b.words_[i]) return words_[i] < b.words_[i] ? -1 : 1;
    return 0;
}

BigInt BigInt::operator-() const {
    BigInt result(*this);
    if (!is_zero()) result.negative_ = !negative_;
    return result;
}

namespace {
#if defined(_M_X64) || (defined(__x86_64__) && defined(__SIZEOF_INT128__))
void multiply_pairs(Digit* out, const Digit* x, std::size_t m,
                    const Digit* y, std::size_t n) noexcept {
    for (std::size_t i = 0; i < m; i += 2) {
        const Pair a = i + 1 < m ? read_pair(x + i) : x[i];
        Pair carry = 0;
        std::size_t j = 0;
        for (; j + 1 < n; j += 2) {
            auto* dest = out + i + j;
            write_pair(dest, multiply_add_pair(a, read_pair(y + j), read_pair(dest), carry));
        }
        if (j < n) {
            auto* dest = out + i + j;
            write_pair(dest, multiply_add_pair(a, y[j], read_pair(dest), carry));
            j += 2;
        }
        write_pair(out + i + j, carry);
    }
}

#endif
} // namespace

BigInt::BigInt(const BigInt& a, const BigInt& b, bool subtract) {
    const bool difference = (a.negative_ != b.negative_) != subtract;
#if defined(_M_X64) || defined(__x86_64__)
    if (a.words_.size() <= 8 && b.words_.size() <= 8) {
        // Four fixed-width pairs. A final borrow encodes a negative
        // difference modulo 2^256, so no magnitude scan is needed.
        static_assert(detail::Magnitude::limit > 8);
        auto* dst = words_.data();
        const auto* x = a.words_.data();
        const auto* y = b.words_.data();
        unsigned char carry = 0;
        const auto step = [&](auto subtracting, std::size_t i) {
            Pair z;
            if constexpr (decltype(subtracting)::value)
                carry = _subborrow_u64(carry, read_pair(x + i), read_pair(y + i), &z);
            else carry = _addcarry_u64(carry, read_pair(x + i), read_pair(y + i), &z);
            write_pair(dst + i, z);
        };
        const auto run = [&](auto op) {
            step(op, 0);
            step(op, 2);
            step(op, 4);
            step(op, 6);
        };
        if (difference) {
            run(std::true_type{});
            if (carry) {
                constexpr Word zero[8]{};
                combine_words<true>(dst, zero, 8, dst, 8);
            }
        } else {
            run(std::false_type{});
            dst[8] = carry;
        }
        negative_ = a.negative_ != (difference && carry);
        words_.resize(8 + dst[8]);
        if (!dst[7] && !dst[8]) normalize();
        return;
    }
#endif
    const bool reverse = difference ? a.compare_magnitude(b) < 0 : a.words_.size() < b.words_.size();
    const auto& large = reverse ? b : a;
    const auto& small = reverse ? a : b;
    words_.prepare_result(large.words_.size());
    negative_ = large.negative_;
    if (reverse && subtract) negative_ = !negative_;
    auto* dst = words_.data();
    const auto* src = small.words_.data();
    const auto n = words_.size(), m = small.words_.size();
    if (difference) {
        combine_words<true>(dst, large.words_.data(), n, src, m);
        normalize();
    } else if (combine_words<false>(dst, large.words_.data(), n, src, m)) {
        words_.push_back(1);
    }
}

BigInt operator*(const BigInt& a, const BigInt& b) {
    if (a.is_zero() || b.is_zero()) return {};
    if (a.words_.size() > b.words_.size()) return b * a;
    BigInt result;
#if defined(_M_X64) || (defined(__x86_64__) && defined(__SIZEOF_INT128__))
    if (a.words_.size() >= 2) {
        const auto m = a.words_.size(), n = b.words_.size();
        result.words_.resize(m + (m & 1) + n + (n & 1));
        multiply_pairs(result.words_.data(), a.words_.data(), m, b.words_.data(), n);
        result.negative_ = a.negative_ != b.negative_;
        result.normalize();
        return result;
    }
#endif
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

} // namespace radix::arithmetic
