from fractions import Fraction
import math
import operator
import random

import pytest

from radix.arithmetic import BigInt, FixedPoint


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
