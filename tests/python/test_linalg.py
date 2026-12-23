import math

import numpy as np
import pytest

from radix import linalg


def test_vectors_and_cancellation():
    assert linalg.sum([]) == linalg.dot([], []) == linalg.norm([]) == 0.0
    assert linalg.sum([1e16, 1, -1e16]) == 1.0
    assert linalg.dot([1e16, 1, -1e16], (1, 1, 1)) == 1.0
    assert linalg.dot(a=[1, 2, 3], b=[4, 5, 6]) == 32
    assert linalg.sum([math.inf, 1]) == math.inf
    assert math.isnan(linalg.sum([math.inf, -math.inf]))
    assert math.isnan(linalg.dot([math.inf], [0]))
    assert math.isnan(linalg.norm([math.nan]))
    assert linalg.norm([math.nan, math.inf]) == math.inf


@pytest.mark.parametrize("scale", [1.0, 1e-300, 1e300])
def test_scaled_norm(scale):
    x = [3 * scale, 4 * scale]
    assert math.isclose(linalg.norm(x), math.hypot(*x), rel_tol=2e-15)


def test_strides_types_and_readonly():
    x = np.arange(15, dtype=np.int32)[::-2]
    y = np.linspace(-3, 4, len(x), dtype=np.float32)
    y.setflags(write=False)
    assert linalg.dot(x, y) == np.dot(x.astype(float), y.astype(float))
    z = np.ndarray((3,), dtype=np.float64, buffer=bytearray(25), offset=1)
    z[:] = [1.5, 2.5, 3.5]
    assert linalg.sum(z) == 7.5
    assert linalg.sum(np.array([1, 2], dtype=">f8")) == 3


@pytest.mark.parametrize("m,k,n", [(2, 3, 5), (8, 11, 2), (0, 3, 5), (3, 0, 5), (2, 3, 0)])
def test_matmul(m, k, n):
    rng = np.random.default_rng(21)
    a = rng.normal(size=(k, m)).T
    b = rng.normal(size=(k, n))[:, ::-1]
    c = linalg.matmul(a, b)
    assert c.shape == (m, n)
    assert c.dtype == np.float64
    np.testing.assert_allclose(c, a @ b, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("cols", [1, 31, 32, 33, 65])
def test_matmul_matches_dot_across_blocks(dtype, cols):
    a = np.array([[1e16, 1, -1e16], [1, 2, 3]], dtype=dtype)
    b = np.ones((3, cols), dtype=dtype)
    product = linalg.matmul(a, b)
    assert product.dtype == dtype
    assert linalg.dot(a[0], b[:, 0]) == 1
    np.testing.assert_array_equal(product[0], np.ones(cols))
    np.testing.assert_array_equal(product[1], np.full(cols, 6))


def test_dtype_rules():
    a = np.eye(3, dtype=np.float32)
    assert linalg.matmul(a, a.astype(np.float64)).dtype == np.float64
    assert linalg.matmul(a.astype(np.float16), a).dtype == np.float32
    assert linalg.matmul(a, a.astype(int)).dtype == np.float64
    assert linalg.matmul(a.astype(">f4"), a).dtype == np.float32


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_product_roundoff_survives_cancellation(dtype):
    eps = np.finfo(dtype).eps
    x = np.array([1 + eps, -1], dtype=dtype)
    y = np.array([1 - eps, 1], dtype=dtype)
    # The first product would round to one at the input precision.
    expected = -float(eps) ** 2
    assert linalg.dot(x, y) == expected
    assert linalg.matmul(x[None, :], y[:, None])[0, 0] == expected
