import math

import numpy as np
import pytest

from radix import arithmetic as ar


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("name", ["add", "subtract", "multiply", "divide", "fmod"])
def test_binary(name, dtype):
    fn, ref = getattr(ar, name), getattr(np, name)
    x = np.array([[-7, -0., 0., 1, 5, np.inf, np.nan]], dtype)
    y = np.array([[3], [-0.], [-2], [np.inf], [np.nan]], dtype)
    with np.errstate(all="ignore"):
        for a, b in [(x, y), (y, x), (x, dtype(3)), (dtype(1), y)]:
            result = fn(a, b)
            expected = ref(a, b)
            assert result.dtype == dtype
            np.testing.assert_equal(result, expected)
            np.testing.assert_equal(np.signbit(result[expected == 0]), np.signbit(expected[expected == 0]))
    assert fn(7, 2) == ref(7., 2.)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_rounding(dtype):
    x = np.array([-np.inf, -2.5, -1.5, -0.5, -0., 0., 0.5, 1.5, 2.5, np.inf, np.nan], dtype)
    for fn, ref in [(ar.abs, np.abs), (ar.trunc, np.trunc), (ar.floor, np.floor), (ar.ceil, np.ceil)]:
        result = fn(x)
        np.testing.assert_equal(result, ref(x))
        np.testing.assert_equal(np.signbit(result[:-1]), np.signbit(ref(x)[:-1]))
    np.testing.assert_equal(ar.round(x), [-np.inf, -3, -2, -1, -0., 0., 1, 2, 3, np.inf, np.nan])
    assert ar.round(np.nextafter(dtype(.5), dtype(0))) == 0
    assert math.copysign(1, ar.round(-0.1)) == -1


def test_ieee_division_and_remainder():
    assert ar.divide(1, -0.0) == -math.inf
    assert math.isnan(ar.divide(0, 0))
    assert math.isnan(ar.fmod(1, 0))
    assert ar.fmod(-7, 3) == -1
    assert math.copysign(1, ar.fmod(-6, 3)) == -1
    assert ar.fmod(np.finfo(float).max, np.finfo(float).smallest_subnormal) == 0


@pytest.mark.parametrize("dtype,word", [(np.float32, np.uint32), (np.float64, np.uint64)])
def test_remainder_extreme_exponents_and_integer_boundaries(dtype, word):
    rng = np.random.default_rng(52)
    a, b = rng.integers(0, np.iinfo(word).max, size=(2, 16385), dtype=word).view(dtype)
    x = np.linspace(-100, 100, 1025, dtype=dtype)
    y = dtype(0.25)
    with np.errstate(all="ignore"):
        for left, right in ((a, b), (a, y), (y, b), (np.nextafter(x, dtype(0)), y),
                            (np.nextafter(x, dtype(np.inf)), y)):
            result, ref = ar.fmod(left, right), np.fmod(left, right)
            np.testing.assert_array_equal(result, ref)
            np.testing.assert_array_equal(np.signbit(result[ref == 0]), np.signbit(ref[ref == 0]))
