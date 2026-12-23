import math

import numpy as np
import pytest

from radix import elementary


def test_sqrt_boundaries():
    tiny = np.finfo(np.float64).smallest_subnormal
    for x in (0.0, 1.0, 2.0, 9.0, tiny, np.finfo(float).max, math.inf):
        assert elementary.sqrt(x) == math.sqrt(x)
    assert math.copysign(1, elementary.sqrt(-0.0)) == -1
    for x in (-1, -math.inf, math.nan):
        assert math.isnan(elementary.sqrt(x))


def test_sqrt_near_powers_of_two():
    for exp in range(-1074, 1024):
        x = math.ldexp(1.0, exp)
        for value in (math.nextafter(x, 0.0), x, math.nextafter(x, math.inf)):
            assert elementary.sqrt(value) == math.sqrt(value)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_batch_sqrt(dtype):
    x = np.array([[-0.0, 0, 3], [np.inf, 7, -1]], dtype=dtype)[:, ::-1]
    out = elementary.sqrt(x)
    assert out.dtype == dtype and out.shape == x.shape
    with np.errstate(invalid="ignore"):
        np.testing.assert_equal(out, np.sqrt(x))
    assert np.signbit(out[0, 2])
    assert elementary.sqrt(dtype(2)) == float(np.sqrt(dtype(2)))
    assert elementary.sqrt(np.empty((2, 0), dtype=dtype)).shape == (2, 0)


def test_float32_subnormal():
    x = np.array([np.finfo(np.float32).smallest_subnormal, np.finfo(np.float32).max], np.float32)
    np.testing.assert_array_equal(elementary.sqrt(x), np.sqrt(x))
