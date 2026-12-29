#include "exact.hpp"
#include "integer_rounding.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <type_traits>

namespace radix::numeric {
namespace {

using namespace fixed;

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
    return rounded_units<T>(magnitude, length, negative);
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
    return *fixed::quotient<T>(a, b, na, nb, negative);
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
