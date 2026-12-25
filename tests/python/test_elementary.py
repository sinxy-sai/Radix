import math

import numpy as np
import pytest

from radix import elementary


@pytest.mark.parametrize("op", ["sin", "cos", "tan", "exp"])
def test_float32_vector_rounding(op):
    fn = getattr(elementary, op)
    limit = 87 if op == "exp" else 2**20
    rng = np.random.default_rng(741)
    x = np.concatenate((rng.uniform(-limit, limit, 1025),
                        rng.uniform(-2, 2, 256),
                        np.arange(-20, 21) * np.pi / 2,
                        [-0., 0., 1e-42, -1e-42, -limit, limit, limit + 1, -limit - 1,
                         np.inf, -np.inf, np.nan])).astype(np.float32)
    expected = np.array([fn(t) for t in x], dtype=np.float32)
    got = fn(x)
    np.testing.assert_array_equal(got, expected)
    np.testing.assert_array_equal(np.signbit(got[got == 0]), np.signbit(expected[expected == 0]))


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


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("name", ["exp", "exp2", "expm1", "log", "log1p", "log2", "log10",
                                  "sin", "cos", "tan", "asin", "acos", "atan"])
def test_unary_functions(name, dtype):
    fn = getattr(elementary, name)
    ref = getattr(np, {"asin": "arcsin", "acos": "arccos", "atan": "arctan"}.get(name, name))
    x = np.array([[-np.inf, -2, -1, -.5, -0., 0., .125], [.5, 1., 2., 5., 8., np.inf, np.nan]], dtype)
    x = x[:, ::-1]
    out = fn(x)
    assert out.shape == x.shape and out.dtype == dtype
    with np.errstate(all="ignore"):
        expected = ref(x.astype(float)).astype(dtype)
    np.testing.assert_allclose(out, expected, rtol=6*np.finfo(dtype).eps, atol=0, equal_nan=True)
    np.testing.assert_equal(np.signbit(out[expected == 0]), np.signbit(expected[expected == 0]))
    assert fn(dtype(.5)) == out[1, -1]


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_power_and_angles(dtype):
    x = np.array([-np.inf, -2, -1, -0., 0., .5, 1., 2., np.inf, np.nan], dtype)
    y = np.array([-np.inf, -3, -2, -.5, -0., 0., .5, 1., 2., 3., np.inf, np.nan], dtype)[:, None]
    with np.errstate(all="ignore"):
        for fn, ref, a, b in [(elementary.pow, np.power, x, y), (elementary.atan2, np.arctan2, y, x)]:
            got = fn(a, b)
            expected = ref(a, b)
            assert got.dtype == dtype and got.shape == (y.size, x.size)
            np.testing.assert_allclose(got, expected, rtol=6*np.finfo(dtype).eps, atol=0, equal_nan=True)
            np.testing.assert_equal(np.signbit(got[expected == 0]), np.signbit(expected[expected == 0]))
    assert elementary.atan2(y=-0., x=-0.) == -math.pi
    assert elementary.pow(-1., 2**53 - 1) == -1.
    assert elementary.pow(-1., 2**53) == 1.


def test_exponential_boundaries_and_near_one():
    tiny = math.ulp(0.)
    assert elementary.exp2(-1074) == tiny
    assert elementary.exp2(-1075) == 0
    assert elementary.exp2(1024) == math.inf
    assert elementary.log2(tiny) == -1074
    for fn, midpoint, lead in ((elementary.exp, 2.**-53, 1.), (elementary.expm1, 2.**-52, 2.**-52)):
        expected = math.nextafter(lead, math.inf)
        assert fn(midpoint) == expected
        assert np.all(fn(np.full(5, midpoint)) == expected)
    for x in [-tiny, tiny, -1e-20, 1e-20]:
        assert elementary.expm1(x) == x
        assert elementary.log1p(x) == x
    for x in [math.nextafter(1., 2.), math.nextafter(1., 0.)]:
        for y in (1e16, -1e16, 1e18):
            assert math.isclose(elementary.pow(x, y), math.pow(x, y), rel_tol=5e-16)
