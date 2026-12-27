"""Real symmetric spectra, repeated roots and exponent extremes."""

import inspect

import numpy as np
import pytest

from radix import core, linalg as la


def check(a):
    n = a.shape[0]
    before = a.copy()
    d, v = la.eigh(a)
    assert d.shape == (n,) and v.shape == (n, n)
    assert d.dtype == v.dtype == a.dtype
    np.testing.assert_array_equal(d, la.eigvalsh(a))
    np.testing.assert_array_equal(a, before)
    assert np.all(d[1:] >= d[:-1])
    if n:
        eps = np.finfo(a.dtype).eps
        scale = np.max(abs(a)) or 1
        tol = 32 * eps * np.sqrt(n)
        np.testing.assert_allclose(v.T @ v, np.eye(n), atol=tol, rtol=0)
        # Rescale before matrix products, even if A is close to overflow.
        v = v.astype(float)
        x = a.astype(float) / scale
        np.testing.assert_allclose(x @ v, v * (d / scale), atol=tol, rtol=tol)
        np.testing.assert_allclose((v * (d / scale)) @ v.T, x, atol=tol, rtol=tol)
        np.testing.assert_allclose(d / scale, np.linalg.eigvalsh(x), atol=tol, rtol=tol)


@pytest.mark.parametrize("mode", ["auto", "scalar"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("n", [0, 1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 34, 65, 97])
def test_symmetric_eigenpairs(n, dtype, mode):
    rng = np.random.default_rng(n + 125)
    a = rng.normal(size=(n, n))
    a = (a + a.T).astype(dtype)
    with core.execution(simd=mode):
        check(a[::-1, ::-1])
        check(np.ones_like(a))
        check(np.diag(np.arange(n) % 3).astype(dtype))
        if n:
            q = np.linalg.qr(a.astype(float))[0]
            b = (q * np.where(np.arange(n) % 3, 2., -1.)) @ q.T
            check(((b + b.T) * .5).astype(dtype, order="F"))


def test_very_different_blocks():
    x = np.array([[2., -1., 0.], [-1., 2., -1.], [0., -1., 2.]])
    at = [0, 2, 5]
    other = [1, 3, 6]
    a = np.zeros((7, 7))
    a[np.ix_(at, at)] = np.ldexp(x, -990)
    a[np.ix_(other, other)] = np.ldexp(x, 990)
    a[4, 4] = -np.finfo(float).max
    d, v = la.eigh(a)
    assert d[0] == -np.finfo(float).max and abs(v[4, 0]) == 1
    np.testing.assert_array_equal(d, la.eigvalsh(a))
    for indices, columns, shift in ((at, slice(1, 4), 990), (other, slice(4, 7), -990)):
        w = v[indices, columns]
        np.testing.assert_allclose(w.T @ w, np.eye(3), atol=2e-15, rtol=0)
        y = np.ldexp(d[columns], shift)
        np.testing.assert_allclose(y, 2 + np.array([-1, 0, 1]) * np.sqrt(2.), rtol=2e-15)
        np.testing.assert_allclose(x @ w, w * y, atol=3e-15, rtol=0)


def test_pair_extremes():
    tiny = np.nextafter(0., 1.)
    largest = np.finfo(float).max
    for factor in (tiny, 1., largest):
        d, q = la.eigh([[factor, factor], [factor, factor]])
        assert d[0] == 0 and d[1] == (2. * float(factor))
        np.testing.assert_allclose(q.T @ q, np.eye(2), atol=3e-16, rtol=0)
    d = la.eigvalsh([[largest, tiny], [tiny, tiny]])
    np.testing.assert_array_equal(d, [tiny, largest])
    for x in (np.nextafter(1., 2.), np.nextafter(1., 0.)):
        d = la.eigvalsh([[1., 1.], [1., x]])
        assert d[0] == (x - 1.) / 2.


@pytest.mark.parametrize("fn", [la.eigh, la.eigvalsh])
def test_eigen_validation(fn):
    assert fn.__doc__ and inspect.signature(fn)
    for bad in (np.nan, -np.inf, np.inf):
        with pytest.raises(ValueError, match="finite"):
            fn([[bad]])
    with pytest.raises(la.LinAlgError, match="symmetric"):
        fn([[2., 1.], [np.nextafter(1., 2.), 2.]])
    with pytest.raises(core.ShapeError):
        fn([1., 2.])
    with pytest.raises(core.ShapeError):
        fn(np.empty((0, 1)))
    with pytest.raises(TypeError):
        fn([[1j]])


@pytest.mark.parametrize("sign", [-1, 1])
def test_rank_one_trace(sign):
    x = np.array([1., 2., -3., 4., 0., -7., 8., 13.])
    a = sign * np.outer(x, x)
    for shift in (-950, 0, 950):
        scaled = np.ldexp(a, shift)
        check(scaled)
        d = la.eigvalsh(scaled)
        np.testing.assert_array_equal(d, np.sort([np.trace(scaled)] + [0.] * (len(x)-1)))
