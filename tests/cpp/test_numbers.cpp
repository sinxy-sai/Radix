#include <radix/arithmetic.hpp>
#include "check.hpp"

#include <cstdint>
#include <limits>
#include <string>
#include <utility>

using radix::arithmetic::BigInt;
using radix::arithmetic::FixedPoint;

template <class I>
void conversions() {
    const BigInt lo(std::numeric_limits<I>::min()), hi(std::numeric_limits<I>::max());
    check(lo.to_integer<I>() == std::numeric_limits<I>::min(), "minimum integer");
    check(hi.to_integer<I>() == std::numeric_limits<I>::max(), "maximum integer");
    check(!(lo - 1).to_integer<I>().has_value(), "integer too small");
    check(!(hi + 1).to_integer<I>().has_value(), "integer too large");
    check((lo - lo).to_integer<I>() == 0, "integer zero");
}

int main() {
    conversions<std::int8_t>();
    conversions<std::uint8_t>();
    conversions<std::int16_t>();
    conversions<std::uint16_t>();
    conversions<std::int32_t>();
    conversions<std::uint32_t>();
    conversions<std::int64_t>();
    conversions<std::uint64_t>();
    const BigInt zero("-000");
    const BigInt a("18446744073709551616"), b("+4294967297");
    check(zero == 0 && (-zero).to_string() == "0", "canonical zero");
    check(BigInt(std::numeric_limits<std::uint64_t>::max()) + 1 == a, "carry through two words");
    check(BigInt(std::numeric_limits<std::int64_t>::min()) * -2 == a, "minimum signed input");
    check(a.bit_length() == 65 && (a - 1).bit_length() == 64, "borrow");
    check(b * (b - 2) == a - 1 && (a * a).bit_length() == 129, "multiword product");
    check((-a) / b == -4294967295LL && (-a) % b == -1, "truncated negative divmod");
    check(a / (-b) == -4294967295LL && a % (-b) == 1, "negative divisor");
    check(BigInt::from_bytes(a.magnitude_bytes(), true) == -a, "byte conversion");
    for (std::size_t size = 0; size <= 193; ++size) {
        const std::string bytes(size, '\xff');
        auto n = BigInt::from_bytes(bytes);
        check(n.magnitude_bytes() == bytes, "little-endian round trip");
        check(BigInt::from_bytes(bytes + std::string(72, '\0')) == n, "trailing zero bytes");
        check(((n + 42) - n).to_integer<int>() == 42, "conversion after cancellation");
    }
    for (const std::int64_t count : {0, 1, 7, 31, 32, 33, 63, 64, 65, 255, 319, 320, 321, 2048}) {
        const auto unit = BigInt{1} << count;
        check(unit.bit_length() == std::size_t(count + 1), "shift introduces zero limbs");
        check((-b << count) == -b * unit && ((-b << count) >> count) == -b,
              "shifted negative integer round trip");
        check((((-a << count) - 1) >> count) == -a - 1 &&
              (((a << count) + unit - 1) >> count) == a, "right shift rounds down");
        check(((-unit) >> (count + 1)) == -1 && (unit >> (count + 1)) == 0,
              "right shift beyond magnitude");
    }
    expect_error<std::invalid_argument>([&] { (void)(a << -1); }, "negative left shift");
    expect_error<std::invalid_argument>([&] { (void)(zero >> -1); }, "negative right shift");
    const BigInt full = BigInt::from_bytes(std::string(32, '\xff'));
    const BigInt local_max = BigInt::from_bytes(std::string(40, '\xff'));
    auto wide = -(local_max + 1);
    const auto backup = wide;
    BigInt moved = std::move(wide);
    check(wide == 0 && !wide.negative() && moved == backup, "move heap magnitude");
    wide = -moved - 1;
    check(wide == local_max && wide.magnitude_bytes().size() == 40, "return to inline magnitude");
    moved = std::move(wide);
    check(wide == 0 && moved + backup == -1 && moved - local_max == 0, "move inline magnitude");
    check((full + 1).bit_length() == 257 && -full - 1 == -(full + 1), "carry past 256 bits");
    check((-a).to_string() == "-18446744073709551616", "decimal output");
    check(-a < -b && a > b && -b < 0, "ordering");
    expect_error<radix::DivisionByZero>([&] { (void)(a / zero); }, "division by zero");
    expect_error<std::invalid_argument>([] { BigInt bad("123_4"); }, "invalid decimal");

    using F = FixedPoint;
    const auto x = F::from_ratio(3, 2), y = F(-2);
    check(x.raw() == 98304 && (x * y).to_double() == -3, "fixed product");
    check((x / y).to_double() == -0.75 && (x + y).to_double() == -0.5, "fixed arithmetic");
    check(x.rescale(8) == x && x.rescale(8).raw() == 384, "exact rescaling");
    check(F::from_ratio(-1, 2, 0).raw() == -1 && F::from_ratio(-1, -2, 0).raw() == 1, "halfway");
    check(F::from_raw(-1, 1).rescale(0).raw() == -1, "negative rescaling tie");
    check(F::from_raw(-2147483648LL, 31).to_double() == -1, "signed fraction endpoint");
    expect_error<std::overflow_error>([] { (void)-F(-32768); }, "negation overflow");
    expect_error<std::overflow_error>([] { (void)(F(256) * F(256)); }, "product overflow");
    expect_error<std::invalid_argument>([&] { (void)(x + y.rescale(12)); }, "mismatched formats");
    expect_error<radix::DivisionByZero>([&] { (void)(x / F(0)); }, "zero denominator");
}
