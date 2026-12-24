import gc
import math

import numpy as np
import pytest

from radix import core, linalg as la


def test_vectors():
    assert set(la.__all__) == {"sum", "dot", "norm", "matvec", "matmul"}
    assert la.sum([]) == la.dot([], []) == la.norm([]) == 0.0
    assert la.sum([1e16, 1, -1e16]) == 1.0
    assert la.dot(a=[1, 2, 3], b=(4, 5, 6)) == 32.0
    assert la.sum(np.array([1, 2], dtype=">f8")) == 3
    assert la.norm(np.array([3, 4], dtype=np.float16)) == 5
    assert la.sum([math.inf, 1]) == math.inf
    assert math.isnan(la.sum([math.inf, -math.inf]))
    assert math.isnan(la.dot([math.inf], [0]))
    assert math.isnan(la.norm([math.nan]))
    assert la.norm([math.nan, math.inf]) == math.inf


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_rounding_and_overflow(dtype):
    info = np.finfo(dtype)
    m, tiny, eps = info.max, info.smallest_subnormal, info.eps
    vector = lambda v: np.array(v, dtype=dtype)
    assert la.sum(vector([m, m, -m, -m, tiny])) == tiny
    assert la.sum(vector([1, eps / 2, tiny])) == 1 + float(eps)
    assert la.sum(vector([1, eps / 2])) == 1
    assert la.sum(vector([m, m])) == math.inf
    assert la.sum(vector([m, m, -math.inf])) == -math.inf
    assert la.dot(vector([-tiny]), vector([0.5])) == 0
    assert math.copysign(1, la.dot(vector([-tiny]), vector([0.5]))) == -1
    assert la.dot(vector([tiny, tiny]), vector([0.5, 0.5])) == tiny
    assert la.dot(vector([m, m, 1]), vector([2, -2, 1])) == 1
    assert la.dot(vector([m, m, 1]), vector([2, -2, math.inf])) == math.inf
    a = vector([[m, m, 1], [1, 0, 0]])
    b = vector([[2, 0], [-2, 0], [1, -1]])
    np.testing.assert_array_equal(la.matmul(a, b), [[1, -1], [2, 0]])
    np.testing.assert_array_equal(la.matvec(a, b[:, 0]), [1, 2])


@pytest.mark.parametrize("scale", [1.0, 1e-300, 1e300, math.ulp(0.0)])
def test_scaled_norm(scale):
    values = [3 * scale, -4 * scale]
    assert abs(la.norm(values) - math.hypot(*values)) <= math.ulp(math.hypot(*values))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("m,k,n", [(2, 3, 5), (8, 11, 33), (2, 8, 65), (0, 3, 5), (3, 0, 5), (2, 3, 0)])
def test_strided_products(dtype, m, k, n):
    rng = np.random.default_rng(21)
    a = rng.normal(size=(k, m)).astype(dtype).T
    b = rng.normal(size=(k, n)).astype(dtype)[:, ::-1]
    x = rng.normal(size=k).astype(dtype)[::-1]
    a.setflags(write=False)
    y, c = la.matvec(a, x), la.matmul(a, b)
    assert c.shape == (m, n) and y.shape == (m,)
    for result in [y, c]:
        assert result.dtype == dtype and result.flags.c_contiguous
        if result.size:
            assert result.ctypes.data % core.alignment == 0
    tol = 8 * np.finfo(dtype).eps
    np.testing.assert_allclose(c, a.astype(float) @ b.astype(float), rtol=tol, atol=tol)
    np.testing.assert_allclose(y, a.astype(float) @ x.astype(float), rtol=tol, atol=tol)
    for i in range(m):
        assert y[i] == la.dot(a[i], x)
        for j in range(n):
            assert c[i, j] == la.dot(a[i], b[:, j])


def test_dtype_alignment_lifetime():
    a = np.array([[1, 2], [3, 4]], np.float32)
    x = np.ndarray((2,), dtype=np.float64, buffer=bytearray(17), offset=1)
    x[:] = [5, 6]
    y = la.matvec(a, x)
    col = la.matmul(a, [[1, 3], [2, 4]])[:, 1]
    del a, x
    gc.collect()
    assert y.dtype == col.dtype == np.float64
    np.testing.assert_array_equal(y, [17, 39])
    np.testing.assert_array_equal(col, [11, 25])


@pytest.mark.parametrize("fn,args", [
    (la.sum, (1,)), (la.norm, ([[1]],)), (la.dot, ([1], [1, 2])),
    (la.dot, ([[1]], [1])), (la.matvec, ([1], [1])), (la.matvec, ([[1]], [[1]])),
    (la.matvec, ([[1, 2]], [1])), (la.matmul, ([[1]], [1])),
    (la.matmul, (np.zeros((1, 1, 1)), [[1]])), (la.matmul, ([[1, 2]], [[1, 2]])),
])
def test_no_broadcast(fn, args):
    with pytest.raises(core.ShapeError):
        fn(*args)


def test_real_only():
    with pytest.raises(TypeError):
        la.dot([1j], [1])
