#include "integer_division.hpp"
#include <radix/core/error.hpp>

#include <algorithm>
#include <bit>
#include <cstring>
#include <stdexcept>
#include <vector>

#if defined(_M_X64) || defined(__x86_64__)
#include <immintrin.h>
#ifdef _MSC_VER
#include <intrin.h>
#endif
#endif

namespace radix::arithmetic {

using Wide = std::uint64_t;

detail::Magnitude::Heap detail::Magnitude::allocate(std::size_t n) {
    constexpr auto small = memory::alignment / sizeof(Word);
    if (n <= small) return {static_cast<Word*>(memory::detail::acquire_small()), small};
    return {static_cast<Word*>(memory::detail::allocate_bytes(memory::checked_product(n, sizeof(Word)))), n};
}

void detail::Magnitude::release(Heap block) noexcept {
    if (block.capacity == memory::alignment / sizeof(Word)) memory::detail::release_small(block.words);
    else memory::detail::release_bytes(block.words, block.capacity * sizeof(Word));
}

void detail::Magnitude::resize_heap(std::size_t n) {
    // Grow before releasing any storage. Returning to inline storage on
    // shrink cannot allocate, including during normalization.
    if (n <= limit) {
        const auto old = storage_.heap;
        storage_.local = Short{};
        std::copy_n(old.words, n, storage_.local.words);
        release(old);
    } else {
        if (local() || n > storage_.heap.capacity) {
            const auto next = allocate(std::max(n, size_ + size_ / 2));
            std::copy_n(data(), size_, next.words);
            if (!local()) release(storage_.heap);
            storage_.heap = next;
        }
        if (n > size_) std::fill(storage_.heap.words + size_, storage_.heap.words + n, 0);
    }
    size_ = n;
}

void BigInt::normalize() noexcept {
    words_.normalize();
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

BigInt BigInt::operator-() const {
    BigInt result(*this);
    if (!is_zero()) result.negative_ = !negative_;
    return result;
}

namespace {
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

inline Pair divide_high(Pair hi, Pair lo, Pair d, Pair& r) noexcept {
#ifdef _MSC_VER
    return _udiv128(hi, lo, d, &r);
#else
    const auto v = (static_cast<__uint128_t>(hi) << 64) | lo;
    r = static_cast<Pair>(v % d);
    return static_cast<Pair>(v / d);
#endif
}

// Knuth D with base 2^64. Both normalized inputs have an even word
// count, including two spare words above the dividend. The top trial
// digit may saturate, in which case the trial remainder can have 65 bits.
void divide_pairs(Digit* u, std::size_t m, const Digit* v, std::size_t n, Digit* quotient) noexcept {
    const Pair top = read_pair(v + n - 2);
    const Pair second = read_pair(v + n - 4);
    for (std::size_t end = m - n + 2; end; end -= 2) {
        const auto j = end - 2;
        const Pair hi = read_pair(u + j + n), lo = read_pair(u + j + n - 2);
        if (!hi && lo < top) continue;  // quotient storage is zero-initialized
        Pair q, r;
        bool overflow = false;
        if (hi == top) {
            q = ~Pair{0};
            r = lo + top;
            overflow = r < lo;
        } else {
            q = divide_high(hi, lo, top, r);
        }
        const auto next = read_pair(u + j + n - 4);
        while (!overflow) {
            Pair high = 0;
            const Pair low = multiply_add_pair(q, second, 0, high);
            if (high < r || (high == r && low <= next)) break;
            --q;
            r += top;
            overflow = r < top;
        }
        Pair borrow = 0;
        for (std::size_t i = 0; i < n; i += 2) {
            const Pair prod = multiply_add_pair(q, read_pair(v + i), 0, borrow);
            const Pair old = read_pair(u + j + i);
            write_pair(u + j + i, old - prod);
            borrow += old < prod;
        }
        if (hi < borrow) {
            --q;
            combine_words<false>(u + j, u + j, n, v, n);
        }
        if (quotient) write_pair(quotient + j, q);
    }
}
#endif
}  // namespace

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

std::pair<BigInt, BigInt> BigInt::divmod(const BigInt& divisor) const {
    return divide(divisor, true);
}

std::pair<BigInt, BigInt> BigInt::divide(const BigInt& divisor, bool keep_quotient) const {
    if (divisor.is_zero()) throw DivisionByZero("integer division by zero");
    if (compare_magnitude(divisor) < 0) return {BigInt{}, *this};
    BigInt quotient, remainder;
    if (divisor.words_.size() == 1) {
        const auto d = divisor.words_[0];
        if (keep_quotient) {
            quotient = *this;
            remainder = quotient.divide_word(d);
        } else {
            Wide r = 0;
            for (std::size_t i = words_.size(); i-- > 0;) r = ((r << 32) | words_[i]) % d;
            remainder = r;
        }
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
        bool paired = false;
#if defined(_M_X64) || (defined(__x86_64__) && defined(__SIZEOF_INT128__))
        paired = n >= 4 && ((n | m) & 1) == 0;
#endif
        remainder.words_.resize(m + 1 + paired);
        Word* u = remainder.words_.data();
        if (shift) u[m] = normalize_into(words_, u);
        else std::copy_n(words_.data(), m, u);
        decltype(words_) normalized;
        const Word* v = divisor.words_.data();
        if (shift) {
            normalized.resize(n);
            normalize_into(divisor.words_, normalized.data());
            v = normalized.data();
        }
        if (keep_quotient) quotient.words_.resize(m - n + 1 + paired);
#if defined(_M_X64) || (defined(__x86_64__) && defined(__SIZEOF_INT128__))
        if (paired) {
            divide_pairs(u, m, v, n, keep_quotient ? quotient.words_.data() : nullptr);
        } else
#endif
        {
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
                if (keep_quotient) quotient.words_[j] = static_cast<Word>(q);
            }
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
    quotient.negative_ = keep_quotient && (negative_ != divisor.negative_);
    remainder.negative_ = negative_ && !remainder.is_zero();
    return {std::move(quotient), std::move(remainder)};
}

std::pair<BigInt, BigInt> detail::IntegerDivision::floor(const BigInt& a, const BigInt& b,
                                                        bool keep_quotient, bool keep_remainder) {
    auto parts = a.divide(b, keep_quotient);
    auto& [q, r] = parts;
    if (r.is_zero() || a.negative_ == b.negative_) return parts;
    if (keep_quotient) {
        std::size_t i = 0;
        while (i < q.words_.size() && ++q.words_[i] == 0) ++i;
        if (i == q.words_.size()) q.words_.push_back(1);
        q.negative_ = true;
    }
    if (keep_remainder) {
        const auto m = r.words_.size(), n = b.words_.size();
        r.words_.resize(n);
        combine_words<true>(r.words_.data(), b.words_.data(), n, r.words_.data(), m);
        r.negative_ = b.negative_;
        r.normalize();
    }
    return parts;
}

}  // namespace radix::arithmetic
