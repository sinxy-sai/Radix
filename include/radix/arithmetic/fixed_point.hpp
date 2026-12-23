#pragma once

#include <compare>
#include <cstdint>

namespace radix::arithmetic {

// Signed binary fixed point. Value = raw / 2^fractional_bits. Arithmetic
// checks overflow, rounds ties away from zero and never silently rescales.
class FixedPoint {
public:
    explicit FixedPoint(double value, int fractional_bits = 16);
    [[nodiscard]] static FixedPoint from_raw(std::int64_t raw, int fractional_bits = 16);
    [[nodiscard]] static FixedPoint from_ratio(std::int32_t numerator, std::int32_t denominator,
                                              int fractional_bits = 16);
    [[nodiscard]] std::int32_t raw() const noexcept { return raw_; }
    [[nodiscard]] int fractional_bits() const noexcept { return bits_; }
    [[nodiscard]] double to_double() const noexcept;
    [[nodiscard]] FixedPoint rescale(int fractional_bits) const;
    [[nodiscard]] FixedPoint operator-() const;
    [[nodiscard]] bool operator==(const FixedPoint& b) const noexcept;
    [[nodiscard]] std::strong_ordering operator<=>(const FixedPoint& b) const noexcept;
    friend FixedPoint operator+(FixedPoint, FixedPoint);
    friend FixedPoint operator-(FixedPoint, FixedPoint);
    friend FixedPoint operator*(FixedPoint, FixedPoint);
    friend FixedPoint operator/(FixedPoint, FixedPoint);

private:
    struct Raw {};
    FixedPoint(Raw, std::int32_t value, int bits) : raw_(value), bits_(bits) {}
    std::int32_t raw_;
    int bits_;
};

}  // namespace radix::arithmetic
