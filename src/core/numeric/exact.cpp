#include "exact.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <type_traits>
#if defined(_MSC_VER) && defined(_M_X64)
#include <intrin.h>
#endif

namespace radix::numeric {
namespace {

using Word = std::uint64_t;

struct Product {
    Word low, high;
};

// Each factor is at most 54 bits, including the extra bit used for
// testing a square-root midpoint. The cross products fit in 55 bits.
Product multiply(Word a, Word b) noexcept {
#if defined(_MSC_VER) && defined(_M_X64)
    Word high;
    const Word low = _umul128(a, b, &high);
    return {low, high};
#elif defined(__SIZEOF_INT128__)
    const auto value = static_cast<__uint128_t>(a) * b;
    return {static_cast<Word>(value), static_cast<Word>(value >> 64)};
#else
    const Word a0 = static_cast<std::uint32_t>(a), a1 = a >> 32;
    const Word b0 = static_cast<std::uint32_t>(b), b1 = b >> 32;
    const Word cross = a0 * b1 + a1 * b0;
    const Word base = a0 * b0, low = base + (cross << 32);
    return {low, a1 * b1 + (cross >> 32) + (low < base)};
#endif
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

// Given floor(4*S) and a sticky bit for its discarded fraction,
// round sqrt(S) to the nearest integer. The target fits in 108 bits.
Word round_root(Product target, Word sticky) noexcept {
    // The hardware root is just a seed. Integer comparisons establish
    // floor(sqrt(target)) independently of the rounding of this estimate.
    const double estimate = double(static_cast<std::int64_t>(target.high)) * 0x1p64 + double(target.low);
    auto q = static_cast<Word>(static_cast<std::int64_t>(std::sqrt(estimate)));
    const auto exceeds = [&](Word v) {
        const auto p = multiply(v, v);
        return p.high > target.high || (p.high == target.high && p.low > target.low);
    };
    while (exceeds(q)) --q;
    while (!exceeds(q + 1)) ++q;
    auto kept = q >> 1;
    if (q & 1) {
        const auto p = multiply(q, q);
        if (sticky || p.low != target.low || p.high != target.high || (kept & 1)) ++kept;
    }
    return kept;
}

} // namespace

template <Real T> void ExactSum<T>::accumulate(Words& dst, unsigned i, Word word) noexcept {
    while (word) {
        const auto sum = dst[i] + word;
        dst[i++] = sum;
        word = sum < word;
    }
}

template <Real T> void ExactSum<T>::add(T x, T y, unsigned shift) noexcept {
    const Parts<T> a(x), b(y);
    if (a.special() || b.special()) {
        // Infinities of opposite sign and zero times infinity produce NaN.
        special_ += x * y;
        return;
    }
    const auto u = a.significand(), v = b.significand();
    if (!u || !v) return;
    auto& dst = ((a.raw ^ b.raw) & Parts<T>::sign) ? negative_ : positive_;
    const auto offset = a.offset() + b.offset() + shift;
    const auto i = offset / 64, r = offset % 64;
    const auto p = std::same_as<T, float> ? Product{u * v, 0} : multiply(u, v);
    accumulate(dst, i, p.low << r);
    if (r) {
        accumulate(dst, i + 1, (p.high << r) | (p.low >> (64 - r)));
        if constexpr (std::same_as<T, double>) accumulate(dst, i + 2, p.high >> (64 - r));
    } else if constexpr (std::same_as<T, double>) {
        accumulate(dst, i + 1, p.high);
    }
}

template <Real T> void ExactSum<T>::repeat(T x, T y, std::size_t count) noexcept {
    while (count) {
        add(x, y, std::countr_zero(count));
        count &= count - 1;
    }
}

template <Real T> int ExactSum<T>::magnitude(Words& result, bool& negative) const noexcept {
    auto top = positive_.size();
    while (top && positive_[top - 1] == negative_[top - 1]) --top;
    if (!top) return 0;
    negative = positive_[top - 1] < negative_[top - 1];
    const auto& big = negative ? negative_ : positive_;
    const auto& small = negative ? positive_ : negative_;
    Word borrow = 0;
    for (std::size_t i = 0; i < top; ++i) {
        const Word d = big[i] - small[i];
        result[i] = d - borrow;
        borrow = (big[i] < small[i]) || (d < borrow);
    }
    while (!result[top - 1]) --top;
    return static_cast<int>((top - 1) * 64 + std::bit_width(result[top - 1]));
}

template <Real T> T ExactSum<T>::rounded() const noexcept {
    if (special_ != 0) return special_;
    bool negative{};
    Words magnitude{};
    const auto length = static_cast<unsigned>(this->magnitude(magnitude, negative));
    if (!length) return T{};
    if (length > 2 * scale + Limits::max_exponent) return negative ? -Limits::infinity() : Limits::infinity();

    // Round once on the target lattice, including subnormals. The hidden
    // leading bit supplies the first unit of exponent in the IEEE encoding.
    const auto shift = std::max(length, scale + Limits::digits) - Limits::digits;
    const auto kept = leading(magnitude, shift);
    const auto exponent = static_cast<UInt<T>>(shift - scale) << Parts<T>::fraction;
    const auto encoded = static_cast<UInt<T>>(kept) + exponent;
    return std::bit_cast<T>(static_cast<UInt<T>>(encoded | (negative ? Parts<T>::sign : 0)));
}

template <Real T> T ExactSum<T>::normalized(int& exponent, T* tail) const noexcept {
    if (tail) *tail = T{};
    exponent = 0;
    if (special_ != 0) return special_;
    Words value{};
    bool negative{};
    const int length = magnitude(value, negative);
    if (!length) return T{};
    const int saved = std::min(length, Limits::digits);
    const auto significand = leading(value, static_cast<unsigned>(length - saved));
    exponent = length - 2 * static_cast<int>(scale);
    T fraction = std::scalbn(static_cast<T>(significand), -saved);
    if (tail && length > saved) {
        // Reread one more significand. Only the low 64 bits are
        // needed because subtracting the rounded head leaves at
        // most half a unit of that head, including at a carry.
        const auto more = std::min(length - saved, saved);
        const auto next = leading(value, static_cast<unsigned>(length - saved - more));
        const auto remainder = std::bit_cast<std::int64_t>(next - (significand << more));
        const int shift = -saved - more - (fraction == T{1});
        *tail = std::scalbn(static_cast<T>(negative ? -remainder : remainder), shift);
    }
    if (fraction == T{1}) {
        ++exponent;
        fraction = T{0.5};
    }
    return negative ? -fraction : fraction;
}

template <Real T> T ExactSum<T>::divided_by(const ExactSum& divisor) const noexcept {
    if (special_ != 0) return special_;
    Words a{}, b{};
    bool negative{}, invalid{};
    const int nb = divisor.magnitude(b, invalid);
    if (!nb || invalid || divisor.special_ != 0) return Limits::quiet_NaN();
    const int na = magnitude(a, negative);
    if (!na) return T{};
    const auto signed_value = [negative](T v) { return negative ? -v : v; };
    constexpr int least = Limits::min_exponent - Limits::digits;
    int exponent = na - nb;
    if (exponent > Limits::max_exponent) return signed_value(Limits::infinity());
    if (exponent < least - 1) return signed_value(T{});

    // Align the top bits, leaving room to double a remainder. Skip whole
    // trailing zero limbs common to both operands throughout the division.
    static_assert(Words{}.size() * 64 >= bits + 2);
    const auto last = static_cast<unsigned>(std::max(na, nb) / 64);
    const auto shift = [last](Words& v, unsigned count) {
        const auto n = count / 64, r = count % 64;
        for (unsigned i = last + 1; i-- > n;) {
            Word w = v[i - n] << r;
            if (r && i != n) w |= v[i - n - 1] >> (64 - r);
            v[i] = w;
        }
        std::fill_n(v.begin(), n, Word{});
    };
    if (exponent < 0) shift(a, unsigned(-exponent));
    if (exponent > 0) shift(b, unsigned(exponent));
    unsigned first = 0;
    while (!(a[first] | b[first])) ++first;
    const auto compare = [&] {
        for (unsigned i = last + 1; i-- > first;)
            if (a[i] != b[i]) return a[i] < b[i] ? -1 : 1;
        return 0;
    };
    const auto twice = [&] {
        Word carry = 0;
        for (auto i = first; i <= last; ++i) {
            const auto v = a[i];
            a[i] = (v << 1) | carry;
            carry = v >> 63;
        }
    };
    if (compare() < 0) {
        twice();
        --exponent;
    }
    if (exponent >= Limits::max_exponent) return signed_value(Limits::infinity());
    if (exponent < least - 1) return signed_value(T{});

    // 1 <= a/b < 2. Generate only the bits representable at this scale.
    // The final doubled remainder determines rounding, even at half the
    // smallest subnormal, where no significand bits have been generated.
    const int unit = std::max(least, exponent + 1 - Limits::digits);
    Word q = 0;
    for (int k = exponent; k >= unit; --k) {
        q <<= 1;
        if (compare() >= 0) {
            ++q;
            Word borrow = 0;
            for (auto i = first; i <= last; ++i) {
                const Word d = a[i] - b[i];
                const Word next = (a[i] < b[i]) || (d < borrow);
                a[i] = d - borrow;
                borrow = next;
            }
        }
        twice();
    }
    const int midpoint = compare();
    if (midpoint > 0 || (midpoint == 0 && (q & 1))) ++q;
    return signed_value(std::scalbn(static_cast<T>(q), unit));
}

template <Real T> T ExactSum<T>::root() const noexcept {
    if (special_ != 0) return special_;
    auto top = positive_.size();
    while (top && !positive_[top - 1]) --top;
    if (!top) return T{};
    const auto length = static_cast<unsigned>((top - 1) * 64 + std::bit_width(positive_[top - 1]));
    const auto width = (length + 1) / 2;
    if (width > scale + Limits::max_exponent) return Limits::infinity();

    // If the root lattice has spacing 2^d in subnormal units, compare
    // 4*S / 2^(2*d) against odd integer squares. At most 108 bits of
    // the scaled sum are needed, plus a sticky bit for exact halfway cases.
    const auto d = std::max(width, unsigned(Limits::digits)) - Limits::digits;
    Product target{};
    Word sticky = 0;
    if (!d) {
        target = {positive_[0] << 2, (positive_[1] << 2) | (positive_[0] >> 62)};
    } else {
        const auto shift = 2 * d - 2, index = shift / 64, r = shift % 64;
        target = {positive_[index] >> r, positive_[index + 1] >> r};
        if (r) {
            target.low |= positive_[index + 1] << (64 - r);
            target.high |= positive_[index + 2] << (64 - r);
            sticky = positive_[index] << (64 - r);
        }
        for (unsigned i = 0; i < index; ++i) sticky |= positive_[i];
    }
    const auto kept = round_root(target, sticky);
    const auto exponent = static_cast<UInt<T>>(d) << Parts<T>::fraction;
    return std::bit_cast<T>(static_cast<UInt<T>>(exponent + kept));
}

double exact_hypot(double x, double y) noexcept {
    double a = std::abs(x), b = std::abs(y);
    if (std::isinf(a) || std::isinf(b)) return std::numeric_limits<double>::infinity();
    if (std::isnan(a) || std::isnan(b)) return a + b;
    if (a < b) std::swap(a, b);
    const Parts<double> u(a), v(b);
    auto shift = u.offset();
    const auto gap = shift - v.offset();
    // b/a < 2^-27 implies hypot(a,b)-a < a*2^-55, strictly less
    // than half an ulp. Subnormals and the first binade share offset 0.
    if (gap >= 28 || b == 0.) return a;
    const auto high = 2 * u.significand(), low = 2 * v.significand();
    auto target = multiply(high, high);
    auto addend = multiply(low, low);
    Word sticky = 0;
    // Work in the ulps of a. Align the smaller square, keeping all
    // significant bits needed for the comparison against odd squares.
    const auto discard = [&](Product& p, unsigned n) {
        sticky |= p.low << (64 - n);
        p.low = (p.low >> n) | (p.high << (64 - n));
        p.high >>= n;
    };
    if (gap) discard(addend, 2 * gap);
    target.low += addend.low;
    target.high += addend.high + (target.low < addend.low);
    if (target.high >= (Word{1} << 44)) {
        // A carry into the next binade doubles the output spacing.
        if (++shift == 2046) return std::numeric_limits<double>::infinity();
        discard(target, 2);
    }
    return std::bit_cast<double>((Word{shift} << 52) + round_root(target, sticky));
}

template class ExactSum<float>;
template class ExactSum<double>;

} // namespace radix::numeric
