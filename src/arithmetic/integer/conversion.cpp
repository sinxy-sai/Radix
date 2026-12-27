#include <radix/arithmetic/big_int.hpp>
#include "words.hpp"

#include <bit>
#include <charconv>
#include <stdexcept>

namespace radix::arithmetic {

using namespace detail::words;

BigInt BigInt::from_bytes(std::string_view bytes, bool negative) {
    BigInt n;
    n.words_.resize(bytes.size() / 4 + (bytes.size() % 4 != 0));
    if constexpr (std::endian::native == std::endian::little) {
        if (!bytes.empty()) std::memcpy(n.words_.data(), bytes.data(), bytes.size());
    } else {
        for (std::size_t i = 0; i < bytes.size(); ++i)
            n.words_[i / 4] |= Word{static_cast<unsigned char>(bytes[i])} << (8 * (i % 4));
    }
    n.negative_ = negative;
    n.normalize();
    return n;
}

std::string BigInt::magnitude_bytes() const {
    std::string bytes((bit_length() + 7) / 8, '\0');
    if constexpr (std::endian::native == std::endian::little) {
        if (!bytes.empty()) std::memcpy(bytes.data(), words_.data(), bytes.size());
    } else {
        for (std::size_t i = 0; i < bytes.size(); ++i)
            bytes[i] = static_cast<char>(words_[i / 4] >> (8 * (i % 4)));
    }
    return bytes;
}

namespace {

template<class T>
T decimal(std::string_view digits) {
    T block = 0;
    for (char c : digits) {
        const auto digit = static_cast<unsigned>(c - '0');
        if (digit > 9) throw std::invalid_argument("invalid decimal integer");
        block = 10 * block + digit;
    }
    return block;
}

constexpr Digit base = 1000000000;
} // namespace

BigInt::BigInt(std::string_view text) {
    const bool minus = text.starts_with('-');
    if (minus || text.starts_with('+')) text.remove_prefix(1);
    if (text.empty()) throw std::invalid_argument("expected decimal digits");
    while (!text.empty() && text.front() == '0') text.remove_prefix(1);
    if (text.empty()) return;

    if (text.size() <= 19) {
        const auto value = decimal<Wide>(text);
        words_.push_back(static_cast<Word>(value));
        if (value >> 32) words_.push_back(static_cast<Word>(value >> 32));
        negative_ = minus;
        return;
    }

    // Each decimal block adds at most one limb. Reserve the entire
    // magnitude once and accumulate from the most significant group.
#if defined(_M_X64) || (defined(__x86_64__) && defined(__SIZEOF_INT128__))
    constexpr Pair radix = 10000000000000000000ULL;
    constexpr std::size_t width = 19;
    const auto groups = (text.size() - 1) / width + 1;
    words_.resize(2 * groups);
    auto* data = words_.data();
    auto count = text.size() - (groups - 1) * width;
    for (std::size_t i = 0; i < groups; ++i) {
        auto carry = decimal<Pair>(text.substr(0, count));
        for (std::size_t j = 0; j < 2 * i; j += 2)
            write_pair(data + j, multiply_add_pair(read_pair(data + j), radix, 0, carry));
        write_pair(data + 2 * i, carry);
        text.remove_prefix(count);
        count = width;
    }
#else
    constexpr std::size_t width = 9;
    const auto groups = (text.size() - 1) / width + 1;
    words_.resize(groups);
    auto* data = words_.data();
    auto count = text.size() - (groups - 1) * width;
    for (std::size_t i = 0; i < groups; ++i) {
        Wide carry = decimal<Word>(text.substr(0, count));
        for (std::size_t j = 0; j < i; ++j) {
            const auto v = Wide{data[j]} * base + carry;
            data[j] = static_cast<Word>(v);
            carry = v >> 32;
        }
        data[i] = static_cast<Word>(carry);
        text.remove_prefix(count);
        count = width;
    }
#endif
    negative_ = minus;
    normalize();
}

std::string BigInt::to_string() const {
    char head[21];
    auto* start = head + negative_;
    if (negative_) head[0] = '-';
    if (words_.size() <= 2) {
        const auto value = (Wide{words_[1]} << 32) | words_[0];
        const auto last = std::to_chars(start, head + sizeof head, value).ptr;
        return {head, last};
    }

    // Accumulate base-10^9 chunks in one pass over the binary words.
    // 2^256 < (10^9)^9, and (base-1)*2^32 + (2^32-1) fits in uint64.
    detail::Magnitude chunks;
    const auto size = words_.size();
    chunks.resize(size + (size + 7) / 8);
    auto* dst = chunks.data();
    std::size_t count = 0;
    for (std::size_t i = size; i-- > 0;) {
        auto carry = words_[i];
        for (std::size_t j = 0; j < count; ++j) {
            const Wide v = (Wide{dst[j]} << 32) | carry;
            dst[j] = static_cast<Word>(v % base);
            carry = static_cast<Word>(v / base);
        }
        if (carry >= base) {
            dst[count++] = carry % base;
            carry /= base;
        }
        if (carry) dst[count++] = carry;
    }
    const auto last = std::to_chars(start, head + sizeof head, dst[--count]).ptr;
    const auto prefix = static_cast<std::size_t>(last - head);
    std::string result(prefix + 9 * count, '0');
    std::memcpy(result.data(), head, prefix);
    auto* pos = result.data() + prefix;
    while (count) {
        // The leading 1 makes the remaining nine digits zero-padded.
        std::to_chars(head, head + sizeof head, base + dst[--count]);
        std::memcpy(pos, head + 1, 9);
        pos += 9;
    }
    return result;
}

} // namespace radix::arithmetic
