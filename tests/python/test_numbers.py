from fractions import Fraction
import math
import operator
import random

import pytest

from radix.arithmetic import BigInt, FixedPoint


def test_integer_add_sub_crossing_inline_limit():
    edge = 1 << 256
    values = [0, 1, (1 << 64) - 1, 1 << 127, 1 << 192, edge - 1, edge, edge + 1]
    values.extend([(1 << 320) - 1, 1 << 320, (1 << 320) + 1])
    signed = values + [-v for v in values[1:]]
    for a in signed:
        for b in signed:
            x, y = BigInt(a), BigInt(b)
            total, diff = x + y, x - y
            assert int(total) == a + b and int(diff) == a - b
            assert total - y == diff + y == x and x - diff == y


def test_integer_conversions():
    assert not BigInt() and str(BigInt("-000")) == "0"
    assert int(BigInt("+001234567890123456789")) == 1234567890123456789
    # Do not depend on Python's limit for int-to-decimal conversion.
    text = "1234567890" * 600
    value = BigInt(text)
    assert str(value) == text and BigInt(int(value)) == value
    assert (int(value) % 10**10) == 1234567890
    assert operator.index(BigInt(-5)) == -5
    assert BigInt(-7) < -2 < BigInt(1) and BigInt(5) == 5
    assert int(abs(BigInt(-23))) == 23
    for invalid in ("", "+", "-", "10.1", "1 0", "1a", " 42", "3_000"):
        with pytest.raises(ValueError):
            BigInt(invalid)
    with pytest.raises(TypeError):
        BigInt(1.25)
    with pytest.raises(ZeroDivisionError):
        divmod(value, 0)


@pytest.mark.parametrize("bits", [0, 1, 31, 32, 33, 63, 64, 65, 128, 257, 1024, 4096])
def test_integer_arithmetic(bits):
    rng = random.Random(bits)
    for sign_a, sign_b in [(1, 1), (-1, 1), (1, -1), (-1, -1)]:
        for size in (1, 32, max(1, bits // 2), bits + 2):
            a = sign_a * rng.getrandbits(bits)
            b = sign_b * (rng.getrandbits(size) or 1)
            x, y = BigInt(a), BigInt(b)
            assert x.bit_length() == a.bit_length()
            assert str(x) == str(a) and int(x) == a
            assert (x < y) == (a < b) and (x == y) == (a == b)
            assert int(x + y) == a + b and int(a + y) == a + b
            assert int(x - b) == a - b and int(a - y) == a - b
            assert int(x * y) == a * b and int(a * y) == a * b
            assert int(x // b) == a // b and int(x % y) == a % b
            assert divmod(x, y) == divmod(a, b) == divmod(a, y)
            assert a // y == a // b and a % y == a % b


@pytest.mark.parametrize("bits", [31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 511, 2049])
def test_paired_word_carries_and_floor_adjustment(bits):
    for d in ((1 << bits) - 1, (1 << bits) + 1):
        for q in (0, 1, (1 << 64) - 1, (1 << bits) - 1):
            for r in (0, 1, d - 1):
                for a, b in ((q * d + r, d), (-q * d - r, d), (q * d + r, -d)):
                    x, y = BigInt(a), BigInt(b)
                    assert (int(x + y), int(x - y), int(x * y)) == (a + b, a - b, a * b)
                    assert (x < y) == (a < b)
                    assert (int(x // y), int(x % y)) == divmod(a, b)
                    assert tuple(map(int, divmod(x, y))) == divmod(a, b)


def test_long_division_word_boundaries():
    # Near a quotient digit boundary the second-word estimate can
    # still be one too large, requiring an add-back of the divisor.
    rng = random.Random(9834)
    for size in (33, 63, 64, 65, 95, 96, 127, 129, 255, 257, 512, 1024, 4097):
        for b in (2**size - 1, 2**(size - 1) + 1, rng.getrandbits(size) | (1 << (size - 1))):
            for q in (1, 2**32 - 1, 2**32, 2**64 + 1, rng.getrandbits(size)):
                for r in (-1, 0, 1, b - 1):
                    a = b * q + r
                    for x, y in ((a, b), (-a, b), (a, -b), (-a, -b)):
                        u, v = BigInt(x), BigInt(y)
                        assert tuple(map(int, divmod(u, v))) == divmod(x, y)
                        assert int(u // v) == x // y and int(u % v) == x % y


def test_numeric_slots_and_mixed_types():
    x = BigInt(value=-77)
    assert repr(x) == "BigInt('-77')" and str(BigInt(x)) == "-77"
    assert type(3 + x) is BigInt and type(x % 4) is BigInt
    assert int(3 - x) == 80 and divmod(3, x) == divmod(3, -77)
    assert (x < 2) and (2 > x) and (x != "abc")
    assert int(BigInt(2**256) - BigInt(2**256)) == 0
    assert not (BigInt() - BigInt())
    f = FixedPoint.from_ratio(numerator=3, denominator=2, fractional_bits=8)
    assert repr(f) == "FixedPoint.from_raw(384, 8)"
    assert f.rescale(fractional_bits=7).raw == 192
    assert type(f * f) is FixedPoint and f != 1
    for invalid in (lambda: x + 1.25, lambda: x + f, lambda: 2 / f, lambda: f < x):
        with pytest.raises(TypeError):
            invalid()


def nearest(x):
    return (1 if x >= 0 else -1) * math.floor(abs(x) + Fraction(1, 2))


@pytest.mark.parametrize("bits", [0, 1, 8, 16, 24, 30, 31])
def test_fixed_against_exact_rationals(bits):
    rng = random.Random(bits)
    scale = 1 << bits
    for _ in range(80):
        a, b = (rng.randint(-2**31, 2**31 - 1) or 1 for _ in range(2))
        x, y = FixedPoint.from_raw(a, bits), FixedPoint.from_raw(b, bits)
        assert float(x) == a / scale
        assert x.fractional_bits == bits
        assert (x < y) == (a < b)
        for fn, raw in [(operator.add, a + b), (operator.sub, a - b),
                        (operator.mul, nearest(Fraction(a * b, scale))),
                        (operator.truediv, nearest(Fraction(a * scale, b)))]:
            if -2**31 <= raw < 2**31:
                assert fn(x, y).raw == raw
            else:
                with pytest.raises(OverflowError):
                    fn(x, y)


def test_fixed_boundaries():
    f = FixedPoint
    assert not f(0) and f(1.5) == f.from_ratio(3, 2, 4)
    assert (f(-1.5, 0).raw, f(1.5, 0).raw) == (-2, 2)
    assert f.from_ratio(1, 3).raw == 21845
    assert f.from_ratio(-1, 2, 0).raw == -1
    assert f.from_raw(-1, 1).rescale(0).raw == -1
    assert f(1.5).rescale(4).raw == 24
    with pytest.raises(ValueError):
        f(1) + f(2, 8)
    for invalid in (-1, 32):
        with pytest.raises(ValueError):
            f(0, invalid)
    for value in (math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError):
            f(value)
    for value in (32768, -32769, 1e300):
        with pytest.raises(OverflowError):
            f(value)
    with pytest.raises(OverflowError):
        -f(-32768)
    with pytest.raises(OverflowError):
        f.from_raw(2**31)
    with pytest.raises(OverflowError):
        f(1).rescale(31)
    with pytest.raises(ZeroDivisionError):
        f.from_ratio(1, 0)
    with pytest.raises(ZeroDivisionError):
        f(1) / f(0)
