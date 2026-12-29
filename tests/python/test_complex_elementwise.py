"""Exercise immediate, fused, broadcast and aliased complex operations together."""

import inspect
import pickle

import numpy as np
import pytest

from radix import complex as cx, core, tensor as t


def equal_bits(a, b):
    assert a.shape == b.shape and a.dtype == b.dtype
    np.testing.assert_equal(a.view("u1"), b.view("u1"))


def test_native_names():
    for name in cx.__all__:
        fn = getattr(cx, name)
        assert name == fn.__name__ == fn.__qualname__
        assert fn.__module__ == cx.__name__
        assert fn.__doc__ and inspect.signature(fn)
        assert pickle.loads(pickle.dumps(fn)) is fn


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("n", [0, 1, 9, 16, 257, 767])
def test_paths(dtype, n):
    rng = np.random.default_rng(352116)
    x, y = (rng.uniform(-.5, .5, size=(2,n)) + 1j*rng.uniform(.1, .7, size=(2,n))).astype(dtype)
    for name in (*cx._elementwise, "abs"):
        fn = getattr(cx,name)
        if name == "sincos":
            a, b = fn(x)
            equal_bits(a, cx.sin(x))
            equal_bits(b, cx.cos(x))
            c, d = t.evaluate(fn(t.lazy(x)))
            equal_bits(c, a)
            equal_bits(d, b)
            left = x.copy()
            right = np.empty_like(x)
            result = fn(left, out=(left,right))
            assert result[0] is left and result[1] is right
            equal_bits(left, a)
            equal_bits(right, b)
            continue
        args = (x,y) if name in ("add", "subtract", "multiply", "divide", "pow") else (x,)
        result = fn(*args)
        equal_bits(result, fn(t.lazy(x), *args[1:]).eval())
        dst = np.empty_like(result)
        assert fn(*args, out=dst) is dst
        equal_bits(dst,result)
        if result.dtype == dtype:
            inplace = x.copy()
            assert fn(inplace,*args[1:],out=inplace) is inplace
            equal_bits(inplace,result)
        if n:
            scalar = fn(*(a[0] for a in args))
            assert isinstance(scalar, complex if result.dtype == dtype else float)
            equal_bits(np.array([scalar],result.dtype),result[:1])
        if n and len(args) == 2:
            equal_bits(fn(x, y[0]), fn(x,np.full_like(y,y[0])))
            equal_bits(fn(y[0],x), fn(np.full_like(y,y[0]),x))


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_zero_base_powers(dtype):
    z = np.array([complex(x, y) for x in (0., -0.) for y in (0., -0.)], dtype)[:, None]
    w = np.array([0., 1.-2j, 1j, -1., -1.+2j], dtype)
    expected = np.array([1., 0., complex(np.nan, np.nan),
                         complex(np.inf, np.nan), complex(np.inf, np.nan)], dtype)
    for output in (cx.pow(z, w), cx.pow(t.lazy(z), w).eval()):
        assert output.dtype == dtype
        np.testing.assert_equal(output.real, np.broadcast_to(expected.real, (4, 5)))
        np.testing.assert_equal(output.imag, np.broadcast_to(expected.imag, (4, 5)))


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_special_values(dtype):
    values = (0., -0., .5, -.5, 1., -1., np.inf, -np.inf, np.nan)
    a = np.array([complex(x,y) for x in values for y in values],dtype)
    for name in ("negate","real","imag","conj","sqrt","exp","sin","cos","sinh","cosh","abs","angle"):
        op = getattr(cx,name)
        actual = op(a)
        expected = np.array([op(x) for x in a], actual.dtype)
        parts = "f4" if dtype == np.complex64 else "f8"
        c, d = actual.view(parts), expected.view(parts)
        np.testing.assert_equal(c,d)
        np.testing.assert_equal(np.signbit(c[~np.isnan(c)]),np.signbit(d[~np.isnan(d)]))
    limit = np.finfo(dtype).max
    for n in (1, 33):
        data = np.full(n, complex(limit,limit), dtype)
        other = np.full(n, 2+2j, dtype)
        assert cx.multiply(data, other, out=data) is data
        np.testing.assert_equal(data.real,0.)
        np.testing.assert_equal(data.imag,np.inf)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("n", [8, 17, 67])
def test_binary_packets(dtype, n):
    rng = np.random.default_rng(765)
    x, y = (rng.normal(size=(2, n)) + 1j * rng.normal(size=(2, n))).astype(dtype)
    x[2:5] = [complex(-0., 0.), complex(0., -0.), complex(-0., -0.)]
    limit = np.finfo(dtype).max
    indices = [1, n // 2, n - 1]
    x[indices], y[indices] = complex(limit, limit), 2+2j
    for fn in (cx.add, cx.subtract, cx.multiply, cx.divide):
        for left, right in ((x, y), (x, y[1]), (y[1], x)):
            with core.execution(simd="scalar"):
                expected = fn(left, right)
            equal_bits(fn(left, right), expected)
            if fn is cx.multiply:
                np.testing.assert_equal(expected[indices].real, 0.)
                np.testing.assert_equal(expected[indices].imag, np.inf)
            for src in (left, right):
                if src.ndim:
                    dst = src.copy()
                    args = (dst if left is src else left, dst if right is src else right)
                    assert fn(*args, out=dst) is dst
                    equal_bits(dst, expected)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_divide_special_components(dtype):
    info = np.finfo(dtype)
    values = [0., -0., 1., -1., info.max, info.smallest_subnormal, np.inf, -np.inf, np.nan]
    grid = np.array([complex(a, b) for a in values for b in values], dtype)
    order = np.random.default_rng(721).permutation(grid.size**2)
    x, y = np.repeat(grid, grid.size)[order], np.tile(grid, grid.size)[order]
    other = dtype(complex(info.smallest_subnormal, -info.max))
    for left, right in ((x, y), (x, other), (dtype(complex(0., -np.inf)), y)):
        with core.execution(simd="scalar"):
            ref = cx.divide(left, right)
        for src in (left, right):
            if src.ndim:
                out = src.copy()
                args = (out if src is left else left, out if src is right else right)
                assert cx.divide(*args, out=out) is out
                a, b = (u.view(info.dtype) for u in (out, ref))
                np.testing.assert_equal(a, b)
                np.testing.assert_equal(np.signbit(a[~np.isnan(a)]), np.signbit(b[~np.isnan(b)]))


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_divide_zero_components(dtype):
    rng = np.random.default_rng(77)
    x, y = (rng.normal(size=(2, 531)) + 1j * rng.normal(size=(2, 531))).astype(dtype)
    x.real[::11], x.imag[1::9] = -0., 0.
    y.imag[:259] = 0.
    y.imag[259::7], y.real[260::7] = -0., 0.
    for a, b in ((x, y), (x, dtype(-.75)), (x, dtype(1.5j)), (dtype(-.25), y), (dtype(-2j), y)):
        with core.execution(simd="scalar"):
            expected = cx.divide(a, b)
        equal_bits(cx.divide(a, b), expected)
        dst = a.copy() if a.ndim else b.copy()
        args = (dst, b) if a.ndim else (a, dst)
        assert cx.divide(*args, out=dst) is dst
        equal_bits(dst, expected)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_self_division_and_cancellation(dtype):
    rng = np.random.default_rng(472)
    info = np.finfo(dtype)
    z = (rng.normal(size=1027) + 1j*rng.normal(size=1027)).astype(dtype)
    z[:8] = [0., complex(-0., -0.), complex(0., -1.), complex(1., -0.),
             info.max, info.smallest_subnormal, complex(np.inf, 1.), complex(1., np.nan)]
    x = z.copy()
    assert cx.divide(x, x, out=x) is x
    valid = np.isfinite(z) & (z != 0)
    equal_bits(x[valid], np.ones(valid.sum(), dtype))
    assert np.isnan(x[~valid].real).all() and np.isnan(x[~valid].imag).all()

    # The small component cancels across a whole vector, not just a
    # single lane. The result must survive either input being overwritten.
    z = z[8:]
    adjacent = np.nextafter(z.real, 0.)
    for fn, re, im in ((cx.divide, adjacent, z.imag), (cx.multiply, z.imag, adjacent)):
        w = np.empty_like(z)
        w.real, w.imag = re, im
        with core.execution(simd="scalar"):
            expected = fn(z, w)
        for i in range(2):
            args = [z.copy(), w.copy()]
            assert fn(*args, out=args[i]) is args[i]
            equal_bits(args[i], expected)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_complex_validation(dtype):
    x = np.arange(33, dtype=dtype)
    with pytest.raises(core.ShapeError):
        cx.negate(x[:-1], out=x[1:])
    with pytest.raises(core.ShapeError):
        cx.sincos(x,out=(x,x))
    with pytest.raises(TypeError):
        cx.real(x, out=x)
    with pytest.raises(core.ShapeError):
        cx.divide(x,x[:-1])
    original = x.copy()
    x.flags.writeable = False
    with pytest.raises(ValueError):
        cx.conj(x,out=x)
    equal_bits(x,original)
