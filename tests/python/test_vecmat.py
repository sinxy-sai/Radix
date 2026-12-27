"""Row-vector times matrix on dense and signed-stride host and device inputs."""

import numpy as np
import pytest

from radix import complex as cx, core, gpu, linalg as la, tensor as t


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
@pytest.mark.parametrize("shape", [(0, 0), (4, 0), (0, 5), (1, 1), (2, 9), (33, 47), (132, 17)])
def test_vecmat(dtype, shape):
    k, n = shape
    rng = np.random.default_rng(905 + k)

    def values(shape):
        x = rng.normal(size=shape)
        if np.issubdtype(dtype, np.complexfloating):
            x = x + 1j*rng.normal(size=shape)
        return x.astype(dtype)

    x, a = values(k), values(shape)
    api = cx if x.dtype.kind == "c" else la
    expected = np.array([api.dot(x, a[:, i]) for i in range(n)], dtype=dtype)
    for v, m in ((x, a), (x, np.asfortranarray(a)), (x[::-1], a[::-1])):
        np.testing.assert_array_equal(api.vecmat(v, m), expected)
        dst = np.empty(2*n, dtype=dtype)[::-2]
        assert api.vecmat(v, m, out=dst) is dst
        np.testing.assert_array_equal(dst, expected)
        np.testing.assert_array_equal((t.lazy(v) @ m).eval(), expected)
        np.testing.assert_array_equal((v @ t.lazy(m)).eval(), expected)
        np.testing.assert_array_equal(t.vecmat(v, m, device="cpu"), expected)
        assert np.matmul(t.lazy(v), m, out=dst) is dst
        np.testing.assert_array_equal(dst, expected)


def test_vecmat_storage():
    a = np.arange(256., dtype="f8").reshape(16, 16)
    x = a[0].copy()
    expected = x @ a
    assert la.vecmat(x=x, a=a, out=x) is x
    np.testing.assert_array_equal(x, expected)
    out = np.empty(16)
    assert la.vecmat(x, a, out=out) is out
    h = np.broadcast_to(2., (513, 16))
    y = np.broadcast_to(3., (513,))
    np.testing.assert_array_equal(la.vecmat(y, h), np.full(16, 513*6.))
    for v, m in ((x, x), (x[:-1], a), (x[None, :], a), (x, a[None, :, :])):
        with pytest.raises(core.ShapeError):
            la.vecmat(v, m)
    with pytest.raises(core.ShapeError):
        la.vecmat(x, a, out=np.empty((1, 16)))
    with pytest.raises(TypeError):
        la.vecmat(x, a.astype(complex))


@pytest.mark.parametrize("device", gpu.devices(), ids=lambda d: getattr(d, "backend", None))
@pytest.mark.parametrize("dtype", [np.float32, np.complex64])
def test_vecmat_device(device, dtype):
    api = cx if np.issubdtype(dtype, np.complexfloating) else la
    x = np.arange(17, dtype=dtype)
    y = np.arange(17*9, dtype=dtype).reshape(17, 9)
    if api is cx:
        x.imag = 1
        y.imag = y.real % 7
    v, m = gpu.asarray(x, device=device), gpu.asarray(y, device=device)
    dest = gpu.empty((18,), dtype=dtype, device=device)[::-2]
    assert gpu.explain("tensor.vecmat", dtype, device=device).supported
    assert gpu.plan("vecmat", v, m).shape == (9,)
    assert api.vecmat(v, m, out=dest) is dest
    np.testing.assert_array_equal(dest.numpy(), x @ y)
    p = t.plan(t.lazy(v[::-1]) @ m[::-1])
    assert p.operations == ("vecmat",)
    for i in (0, 2):
        v[0] = x[0] = i
        np.testing.assert_array_equal(p().numpy(), x @ y)
    np.testing.assert_array_equal((v @ m).numpy(), x @ y)
    overlap = v[:9]
    assert t.vecmat(v, m, out=overlap) is overlap
    np.testing.assert_array_equal(overlap.numpy(), x @ y)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("mode", ["auto", "avx2"])
def test_vecmat_panels_and_replay(dtype, mode):
    rng = np.random.default_rng(953)
    f = np.finfo(dtype)
    with core.execution(simd=mode, threads=4):
        for k, n in ((8, 8), (31, 33), (64, 255), (127, 256), (128, 257), (129, 511),
                     (513, 1025), (2057, 521), (257, 4097), (16384, 17)):
            a = rng.uniform(-2., 2., (k, n)).astype(dtype)
            x = rng.uniform(-.5, .5, k).astype(dtype)
            x[:4] = [1., 1., 1., 0.]
            a[:, -1] = 0
            a[:3, -1] = [1., f.eps/2, f.smallest_subnormal]
            a[3, 0], a[0, 1], a[4, 2] = np.inf, -np.inf, np.nan
            a[:, 3] = f.smallest_subnormal
            a[0, 4] = f.max
            got = la.vecmat(x, a)
            ref = la.matvec(np.ascontiguousarray(a.T), x)
            # Ignore NaN payload/sign but check both signs of zero.
            np.testing.assert_equal(got, ref)
            np.testing.assert_equal(np.signbit(got[got == 0]), np.signbit(ref[ref == 0]))
            np.testing.assert_equal(la.matmul(x[None,:], a)[0], ref)
            assert got[-1] == 1. + f.eps


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("n", [1025, 1536, 2049, 4097, 4103])
def test_vecmat_wide_strips(dtype, n):
    rng = np.random.default_rng(205 + n)
    info = np.finfo(dtype)
    k = 513
    v = rng.normal(size=k).astype(dtype)
    v[:4] = [1., 1., 1., info.smallest_subnormal]
    # The seven padding columns must never be loaded, even in the last group.
    base = rng.normal(size=(k, n+7)).astype(dtype)
    base[:, n:] = np.nan
    a = base[:, :n]
    a[:, -1] = 0.
    a[:4, -1] = [1., info.eps/2, 0., 1.]
    a[:, -8] = 0.
    a[3, -8] = -info.smallest_subnormal
    with core.execution(threads=1):
        expected = la.matvec(np.ascontiguousarray(a.T), v)
        for mode in ("auto", "avx2"):
            with core.execution(simd=mode):
                got = la.vecmat(v, a)
                np.testing.assert_array_equal(got.view("u1"), expected.view("u1"))
    assert expected[-1] == 1. + info.eps
    assert expected[-8] == 0 and np.signbit(expected[-8])
    with core.execution(threads=4):
        dst = np.empty(n, dtype)
        assert la.vecmat(v, a, out=dst) is dst
        np.testing.assert_array_equal(dst.view("u1"), expected.view("u1"))
