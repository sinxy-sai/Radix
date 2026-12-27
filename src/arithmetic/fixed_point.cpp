#include <radix/arithmetic.hpp>

#include <cmath>
#include <limits>
#include <stdexcept>

namespace radix::arithmetic {
namespace {
using Wide = std::int64_t;

Wide scale(int bits) {
    if (bits < 0 || bits > 31) throw std::invalid_argument("fractional_bits must be in [0, 31]");
    return Wide{1} << bits;
}

void check_format(FixedPoint a, FixedPoint b) {
    if (a.fractional_bits() != b.fractional_bits())
        throw std::invalid_argument("different fixed-point formats, use rescale first");
}

// Shift a nonnegative magnitude, adding half a unit before truncation.
// Inputs are bounded by 2^62 and the bias by 2^30, including at 31 bits.
Wide rounded_shift(Wide n, int bits) noexcept {
    const Wide half = (Wide{1} << bits) >> 1;
    const Wide magnitude = (std::abs(n) + half) >> bits;
    return n < 0 ? -magnitude : magnitude;
}

// Products and scaled numerators have magnitude at most 2^62. Remainders
// are smaller than a 32-bit divisor, so doubling the remainder is safe.
Wide rounded_quotient(Wide n, Wide d) {
    if (d == 0) throw DivisionByZero("fixed-point division by zero");
    const auto q = n / d, r = n % d;
    if (2 * std::abs(r) < std::abs(d)) return q;
    return q + ((n < 0) == (d < 0) ? 1 : -1);
}
}  // namespace

FixedPoint FixedPoint::from_raw(Wide raw, int bits) {
    scale(bits);
    if (raw < std::numeric_limits<std::int32_t>::min() ||
        raw > std::numeric_limits<std::int32_t>::max())
        throw std::overflow_error("fixed-point value out of range");
    return {Raw{}, static_cast<std::int32_t>(raw), bits};
}

FixedPoint::FixedPoint(double value, int bits) : raw_(0), bits_(bits) {
    const auto factor = static_cast<double>(scale(bits));
    if (!std::isfinite(value)) throw std::invalid_argument("expected a finite value");
    const double rounded = arithmetic::round(value * factor);
    if (rounded < -0x1p31 || rounded >= 0x1p31)
        throw std::overflow_error("fixed-point value out of range");
    raw_ = static_cast<std::int32_t>(rounded);
}

FixedPoint FixedPoint::from_ratio(std::int32_t n, std::int32_t d, int bits) {
    return from_raw(rounded_quotient(n * scale(bits), d), bits);
}

double FixedPoint::to_double() const noexcept { return static_cast<double>(raw_) / static_cast<double>(Wide{1} << bits_); }

FixedPoint FixedPoint::rescale(int bits) const {
    return from_raw(rounded_shift(raw_ * scale(bits), bits_), bits);
}

FixedPoint FixedPoint::operator-() const { return from_raw(-Wide{raw_}, bits_); }

std::strong_ordering FixedPoint::operator<=>(const FixedPoint& b) const noexcept {
    return raw_ * scale(b.bits_) <=> b.raw_ * scale(bits_);
}

bool FixedPoint::operator==(const FixedPoint& b) const noexcept { return (*this <=> b) == 0; }

FixedPoint operator+(FixedPoint a, FixedPoint b) {
    check_format(a, b);
    return FixedPoint::from_raw(Wide{a.raw_} + b.raw_, a.bits_);
}

FixedPoint operator-(FixedPoint a, FixedPoint b) {
    check_format(a, b);
    return FixedPoint::from_raw(Wide{a.raw_} - b.raw_, a.bits_);
}

FixedPoint operator*(FixedPoint a, FixedPoint b) {
    check_format(a, b);
    return FixedPoint::from_raw(rounded_shift(Wide{a.raw_} * b.raw_, a.bits_), a.bits_);
}

FixedPoint operator/(FixedPoint a, FixedPoint b) {
    check_format(a, b);
    return FixedPoint::from_raw(rounded_quotient(a.raw_ * scale(a.bits_), b.raw_), a.bits_);
}

}  // namespace radix::arithmetic
