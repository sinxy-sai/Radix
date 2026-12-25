"""Array geometry, ownership, execution and numerical invariants."""

from concurrent.futures import ThreadPoolExecutor
import sys

import numpy as np
import pytest

from radix import _arrays, arithmetic as ar, core, elementary as el, linalg

BINARY = {"add", "subtract", "multiply", "divide", "fmod", "pow", "atan2"}
OPS = [getattr(ar, n) for n in ar.__all__ if n not in ("BigInt", "FixedPoint")]
OPS += [getattr(el, n) for n in el.__all__]


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("fn", OPS)
def test_array_kernels(fn, dtype):
    rng = np.random.default_rng(8905)
    x = rng.uniform(.1, .95, (11, 2, 2093)).astype(dtype)[::-1, :, ::-1].swapaxes(0, 1)
    y = rng.uniform(.25, .9, (11, 1)).astype(dtype)[::-1]
    z = rng.uniform(.25, .9, (1, 1, 2093)).astype(dtype)
    args = (x, y, z) if fn is ar.multiply_add else (x, y) if fn.__name__ in BINARY else (x,)
    reference = fn(*(np.ascontiguousarray(a) for a in np.broadcast_arrays(*args)))
    result = fn(*args)
    fs = [np.array(a.flat[0], dtype=dtype) for a in args]
    assert fn(*(a[()] for a in fs)) == fn(*fs)
    transposed = [np.array(a, order="F") for a in np.broadcast_arrays(*args)]
    column_major = fn(*transposed)
    assert column_major.flags.f_contiguous
    np.testing.assert_array_equal(column_major, reference)
    assert result.dtype == dtype
    np.testing.assert_array_equal(result, reference)
    store = np.full((11, 2, 4186), -1, dtype=dtype)
    out = store.swapaxes(0, 1)[:, :, ::-2]
    with core.execution(threads=4, grain=1024):
        assert fn(*args, out=out) is out
    np.testing.assert_array_equal(out, reference)
    np.testing.assert_array_equal(store[..., 0::2], -1)
    assert fn(*[np.broadcast_to(dtype(.75), (3, 17)) for _ in args]).shape == (3, 17)
    assert fn(*(a[..., :0] for a in args)).shape == (2, 11, 0)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_borrow_and_writeback(dtype):
    a = np.arange(18, dtype=dtype).reshape(3, 6)
    x, y = a[:, :1], a[0, ::-1]
    l, r = _arrays.binary(x, y)
    assert l is x and r is y
    np.testing.assert_array_equal(ar.add(l, r), x + y)
    even, odd = a[:, ::2], a[:, 1::2]
    expected = even.copy() + dtype(1)
    assert ar.add(even, dtype(1), out=odd) is odd
    np.testing.assert_array_equal(odd, expected)
    assert ar.multiply(odd, dtype(3), out=odd) is odd
    np.testing.assert_array_equal(odd, expected * 3)
    original = a.copy()
    repeated = np.lib.stride_tricks.as_strided(a, shape=a.shape, strides=(0, a.itemsize))
    for dst in (a[:, ::-1], repeated, a.T):
        with pytest.raises(core.ShapeError):
            el.log(a, out=dst)
    np.testing.assert_array_equal(a, original)
    read_only = np.broadcast_to(dtype(1), a.shape)
    with pytest.raises(ValueError):
        el.exp(a, out=read_only)
    raw = np.ndarray(a.shape, dtype=dtype, buffer=bytearray(a.nbytes + 1), offset=1)
    raw[...] = a
    np.testing.assert_array_equal(ar.add(raw, a), a * 2)
    with pytest.raises(TypeError):
        ar.add(a, a, out=raw)


def test_geometry_and_promotion():
    assert core.broadcast_shape() == ()
    assert core.broadcast_shape((), (2, 0, 1), (1, 3)) == (2, 0, 3)
    assert ar.add(np.ones((1, 1, 1)), np.arange(3.)).shape == (1, 1, 3)
    assert ar.add(np.ones((1, 1)), np.ones(())).shape == (1, 1)
    assert ar.add(np.empty((0, 1)), np.ones(3)).shape == (0, 3)
    assert ar.multiply_add(1., np.ones((1, 1)), 1.).shape == (1, 1)
    for shapes in (((2, 3), (2,)), ((-1,), ())):
        with pytest.raises(core.ShapeError):
            core.broadcast_shape(*shapes)
    with pytest.raises(core.SizeOverflowError):
        core.broadcast_shape((sys.maxsize, 2))
    with pytest.raises(core.ShapeError):
        core.result_type()
    with pytest.raises(TypeError):
        core.result_type("O")
    assert core.result_type("f2", "f4") == np.dtype("f4")
    assert core.result_type("i4", "f4") == np.dtype("f8")
    assert core.result_type("c8", "f4") == np.dtype("c8")
    assert core.result_type("c8", "f8") == np.dtype("c16")
    for a in ("f2", "f4", ">f4", "f8", "i4", "?", "u8"):
        for b in ("f2", "f4", "f8", "i4"):
            x, y = np.ones(4, a)[::-1], np.arange(4, dtype=b)
            assert ar.add(x, y).dtype == core.result_type(a, b)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_aligned_factories(dtype):
    for shape in ((), (2, 0, 3), (5, 2), (30000,)):
        for fn, val in ((core.empty, None), (core.zeros, 0), (core.ones, 1),
                        (lambda s, d: core.full(s, 7, d), 7)):
            x = fn(shape, dtype)
            assert x.shape == shape and x.dtype == dtype and x.flags.writeable and x.flags.c_contiguous
            assert not x.size or x.ctypes.data % core.alignment == 0
            if val is not None:
                np.testing.assert_array_equal(x, val)
    assert core.full(2, 1j).dtype == np.complex128
    assert core.full(2, 3).dtype == np.float64
    with pytest.raises(core.ShapeError):
        core.empty((-1, 2), dtype)
    with pytest.raises(core.SizeOverflowError):
        core.ones((sys.maxsize, 0), dtype)


def test_scoped_execution():
    assert core.cpu_info().logical_threads >= 1 and 1 <= core.thread_limit() <= 32

    def kernel():
        return core.kernel_for("add", np.float32, 4096)

    before = kernel()
    limit = core.thread_limit()
    with pytest.raises(RuntimeError), core.execution(threads=1, simd="scalar"):
        assert kernel() == "scalar"
        assert linalg.thread_limit() == core.thread_limit() == 1
        with ThreadPoolExecutor(1) as pool:
            assert pool.submit(kernel).result() == before
        with core.execution(grain=16, simd="avx2"):
            assert kernel() != "avx512"
        assert kernel() == "scalar"
        raise RuntimeError
    assert kernel() == before
    assert linalg.thread_limit() == core.thread_limit() == limit
    for bad in (dict(simd="gpu"), dict(threads=-1), dict(grain=0)):
        with pytest.raises(ValueError), core.execution(**bad):
            pass


def test_concurrent_transposes():
    x = np.arange(336 * 257., dtype=float).reshape(336, 257).T
    y = np.arange(257., dtype=float)[:, None]

    def run(i):
        with core.execution(threads=4, grain=1024, simd="scalar" if i % 2 else "auto"):
            return ar.multiply_add(x, y, x[::-1])

    with ThreadPoolExecutor(4) as pool:
        for result in pool.map(run, range(16)):
            np.testing.assert_array_equal(result, x * y + x[::-1])


def test_bounded_pool_and_live_owners():
    core.clear_cache()
    live = core.ones(131072)[::17]
    for n in (16, 4096, 65536, 131072, 262144, 524288, 1048576):
        tmp = core.ones(n)
        del tmp
    assert core.cached_bytes() <= (4 << 20) + (128 << 10) + 4096
    core.clear_cache()
    assert core.cached_bytes() == 0
    np.testing.assert_array_equal(live, 1)
    np.testing.assert_array_equal(core.zeros(131072), 0)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_complex_components_and_lifetime(dtype):
    dt = np.dtype(dtype)
    for shape in (4096, (64, 64), (0, 3), ()):
        a = core.zeros(shape, dt.str)
        assert a.dtype == dt
        np.testing.assert_array_equal(a.real, 0)
        np.testing.assert_array_equal(a.imag, 0)
        a[...] = 2 + 3j
        imaginary = a.imag
        del a
        core.clear_cache()
        np.testing.assert_array_equal(imaginary, 3)
    with pytest.raises(core.SizeOverflowError):
        core.zeros(sys.maxsize // dt.itemsize + 1, dtype)
    with pytest.raises(TypeError):
        core.empty(5, dt.newbyteorder("S"))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_native_descriptor_fast_path(dtype):
    x = np.linspace(.1, 1., 65, dtype=dtype)
    non_native = x.astype(x.dtype.newbyteorder("S"))
    np.testing.assert_array_equal(ar.add(non_native, x), x + x)
    np.testing.assert_array_equal(el.log(non_native), el.log(x))
    out = np.empty_like(x)
    assert ar.add(x, non_native, out=out) is out
    np.testing.assert_array_equal(out, x + x)
    with pytest.raises(TypeError):
        ar.multiply(x, x, out=non_native)
    assert linalg.dot(non_native, x) == linalg.dot(x, x)
