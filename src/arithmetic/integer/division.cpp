#include "division.hpp"
#include "words.hpp"
#include "core/numeric/wide.hpp"
#include <radix/core/error.hpp>
#include <bit>

namespace radix::arithmetic {

using namespace detail::words;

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

namespace {
#if defined(_M_X64) || (defined(__x86_64__) && defined(__SIZEOF_INT128__))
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
            const auto qr = numeric::wide::divide(hi, lo, top);
            q = qr.first;
            r = qr.second;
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
