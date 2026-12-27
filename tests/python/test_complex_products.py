"""Complex product layout, dtype, alias and direct entry contracts."""

import inspect
import pickle

import numpy as np
import pytest

from radix import complex as cx, core, tensor


def bits(x):
    a = np.ascontiguousarray(x)
    return a.view("u4" if a.dtype == np.complex64 else "u8")


@pytest.mark.parametrize("op", [cx.dot, cx.vdot, cx.matvec, cx.vecmat, cx.matmul])
def test_signature(op):
    assert op.__module__ == cx.__name__ and op.__doc__
    assert tuple(inspect.signature(op).parameters) == ("x", "y", "device", "out")
    assert pickle.loads(pickle.dumps(op)) is op


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_vectors(dtype):
    rng = np.random.default_rng(31945)
    for n in (0, 1, 3, 47, 48, 49, 123, 2048, 34937):
        x, y = (rng.normal(size=(2, n)) + 1j*rng.normal(size=(2, n))).astype(dtype)
        for op in (cx.dot, cx.vdot):
            ref = op(x[::-1], y[::-1])
            assert type(ref) is dtype
            np.testing.assert_equal(bits(op(x, y)), bits(ref))
            np.testing.assert_equal(bits(dtype(op(tensor.lazy(x), y).eval())), bits(ref))
            out = np.full((), np.nan+0j, dtype)
            assert op(x, y, out=out) is out
            np.testing.assert_equal(bits(out), bits(ref))
        np.testing.assert_equal(bits(cx.vdot(x.reshape(1,n), y.reshape(n,1))), bits(cx.vdot(x,y)))
        assert cx.vdot(x, x).imag == 0.
    with pytest.raises(core.ShapeError):
        cx.dot(x[:-1], y)
    with pytest.raises(core.ShapeError):
        cx.dot(x.reshape(1, -1), y)
    with pytest.raises(core.ShapeError):
        cx.vdot(x, y[::2])
    assert cx.vdot(np.broadcast_to(dtype(3+4j), (2**32,)),
                   np.broadcast_to(dtype(-2+3j), (2**32,))) == (6+17j) * 2**32


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("simd", ["auto", "scalar"])
def test_products(dtype, simd):
    rng = np.random.default_rng(311)
    with core.execution(simd=simd, threads=4):
        for m, k, n in [(0,2,3), (1,0,3), (2,3,0), (13,51,1), (7,15,9),
                        (33,65,51), (65,131,49), (4,2051,133)]:
            a = (rng.normal(size=(m,k)) + 1j*rng.normal(size=(m,k))).astype(dtype)
            b = (rng.normal(size=(k,n)) + 1j*rng.normal(size=(k,n))).astype(dtype)
            result = cx.matmul(a,b)
            assert result.dtype == dtype and result.shape == (m,n)
            np.testing.assert_equal(bits(cx.matmul(a[:,::-1],b[::-1])), bits(result))
            np.testing.assert_equal(bits(cx.matmul(tensor.lazy(a), b).eval()), bits(result))
            if m and n:
                storage = np.empty(m*n+2, dtype)
                storage[:] = 7-11j
                out = storage[1:-1].reshape(m,n)
                assert cx.matmul(a,b,out=out) is out
                np.testing.assert_equal(bits(out),bits(result))
                np.testing.assert_equal(storage[[0,-1]], 7-11j)
                for i, j in ((0,0), (m-1,n-1), (m//2,n//2)):
                    np.testing.assert_equal(bits(result[i,j]), bits(cx.dot(a[i], b[:,j])))
    a = (rng.normal(size=(33,33)) + 1j*rng.normal(size=(33,33))).astype(dtype)
    b = a.conj().T.copy()
    expected = cx.matmul(a,b)
    np.testing.assert_equal(expected, expected.conj().T)
    with pytest.raises(core.ShapeError):
        cx.matmul(a,a.T,out=a)
    assert cx.matmul(a,b,out=a) is a
    np.testing.assert_equal(bits(a),bits(expected))
    with pytest.raises(TypeError):
        cx.matmul(a,b,out=np.empty(a.shape, "f8"))
    with pytest.raises(core.ShapeError):
        cx.matmul(a,b,out=np.empty(33, dtype))
