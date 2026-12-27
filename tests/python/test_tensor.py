import itertools
import math

import numpy as np
import pytest

from radix import arithmetic, core, elementary, tensor
from radix import complex as cx


def test_evaluate_python_leaves_with_outputs():
    a = np.array(-3.)
    b = np.full(2, -4.)
    values = (1., [2., 3.])
    for wrong, error in ((b[:1], core.ShapeError), (b.astype("f4"), TypeError)):
        with pytest.raises(error):
            tensor.evaluate(values, out=(a, wrong))
        assert a == -3.
        np.testing.assert_array_equal(b, [-4., -4.])
    u, v = tensor.evaluate(values, out=(a, b))
    assert u is a and v is b
    assert a == 1.
    np.testing.assert_array_equal(b, [2., 3.])
    reused, original = tensor.evaluate((4., tensor.lazy(a)), out=(a, None))
    assert reused is a and a == 4. and original == 1.


@pytest.mark.parametrize("storage", [np.int64, np.float16])
def test_plan_binds_a_deferred_host_conversion(storage):
    # A non-register intermediate has no physical strides at planning time.
    # Preserve both conversions, including their rounding, on each execution.
    data = (np.arange(15.) + .3333).reshape(3, 5).T[:, ::-1]
    first = tensor.lazy(data).astype(storage, casting="unsafe")
    result = first.astype(np.float64, casting="unsafe")
    p = tensor.plan(result)
    expected = data.astype(storage).astype(np.float64)
    np.testing.assert_array_equal(p(), expected)
    data[:] = -5.87549
    np.testing.assert_array_equal(p(), data.astype(storage).astype(np.float64))
    replacement = np.arange(15, dtype=storage).reshape(data.shape)
    np.testing.assert_array_equal(p.bind(replacement)(), replacement.astype(np.float64))


@pytest.mark.parametrize("storage", [np.int64, np.float16, np.uint16])
def test_plan_promotes_deferred_host_conversion(storage):
    x = (np.arange(20.) + .3333).reshape(4, 5)[:, ::-1]
    converted = (tensor.lazy(x) + .125).astype(storage, casting="unsafe")
    y = elementary.sin(converted)
    p = tensor.plan((y, converted.sum(axis=1), converted + converted))
    assert len(p.inputs) == 1 and p.inputs[0] is converted

    def check(actual, data):
        expected = elementary.sin(data), tensor.sum(data, axis=1), arithmetic.add(data, data)
        for a, b in zip(actual, expected):
            assert a.dtype == b.dtype
            np.testing.assert_array_equal(a, b)

    for i in [0., 9.75]:
        x[:] += i
        data = (x + .125).astype(storage)
        check(p(), data)
        np.testing.assert_array_equal(y.eval(), elementary.sin(data))
    replacement = np.arange(20, dtype=storage).reshape(x.shape)
    check(p(replacement), replacement)


def test_deferred_integer_storage_respects_exponent_and_explicit_cast():
    x = np.array([-2.**32, -2.7, 0., 4.75, 2.**32])
    e = tensor.lazy(x).astype(np.int64, casting="unsafe")
    dst = e.astype(np.int32, casting="unsafe")
    scaled, casted = tensor.plan((elementary.ldexp(1., e), dst))()
    np.testing.assert_array_equal(scaled, [0., .25, 1., 16., np.inf])
    np.testing.assert_array_equal(casted, [0, -2, 0, 4, 0])


def test_types():
    formats = ("?", "i1", "u1", "i2", "u2", "i4", "u4", "i8", "u8", "f2", "f4", "f8", "c8", "c16")
    for a, b in itertools.product(map(np.dtype, formats), repeat=2):
        wide = any(t.kind in "biu" or t in (np.float64, np.complex128) for t in (a, b))
        expected = (np.complex128 if wide else np.complex64) if "c" in (a.kind, b.kind) else (
            np.float64 if wide else np.float32)
        assert core.result_type(a, b) == expected
        assert core.precision(a).compute == core.result_type(a)
    assert core.precision("c8").accumulator == np.complex128
    assert core.precision("f4").digits == 24 and core.precision("f8").needs_product_residual
    for a, b in (("i8", "f8"), ("i4", "f4"), ("f4", "f2"), ("c8", "f8"), ("i1", "u2")):
        assert not core.can_cast(a, b)
        with pytest.raises(TypeError):
            core.astype(np.ones(2, dtype=a), b)
    assert core.can_cast("u1", "i2") and core.can_cast("f4", "c8")
    x = np.arange(256, dtype="f4")
    assert core.astype(x, "f4", copy=False) is x
    np.testing.assert_array_equal(core.astype(core.astype(x, "f8"), "f4", casting="same_kind"), x)


def test_cpu_schedule():
    assert core.schedule(0).workers == 0
    assert core.schedule(1).workers == 1
    a = core.schedule(2**26, work="arithmetic")
    assert 0 < a.workers <= core.thread_limit()
    assert a.tile & (a.tile - 1) == 0
    assert a.grain <= core.schedule(2**26, work="streaming").grain
    with core.execution(threads=1, grain=51, device="cpu"):
        assert core.schedule(2**26).grain == 51 and core.schedule(2**26).workers == 1
        with core.execution(threads=8):
            assert core.schedule(1000, tasks=3).workers <= 3
    assert core.schedule(2**26, work="arithmetic") == a


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_fuse(dtype):
    a = np.arange(1001, dtype=dtype)[::-1]
    b = np.arange(13, dtype=dtype)[:, None]
    c = np.ones((13, 1001), dtype=dtype)
    x = tensor.lazy(a) * b + c
    a[0] = 7
    out = np.zeros((13, 2002), dtype=dtype)[:, ::2]
    assert x.eval(out=out) is out
    np.testing.assert_array_equal(out, a*b + c)

    @tensor.fuse
    def fn(a, b, c):
        s = a + b
        return (s * s - c) / (s + c)

    s = a + b
    np.testing.assert_array_equal(fn(a, b=b, c=c), (s*s-c)/(s+c))
    np.testing.assert_array_equal(np.sqrt(tensor.lazy(a)+b).eval(), elementary.sqrt(arithmetic.add(a,b)))
    with pytest.raises(core.ShapeError):
        x.eval(out=out.T)
    with pytest.raises(core.ShapeError):
        (tensor.lazy(a) + a).eval(out=a[::-1])
    assert (tensor.lazy(np.empty((0,1),dtype)) + b.T).eval().shape == (0,13)
    e = np.finfo(dtype).eps
    u, v = np.full(257, 1 + e, dtype), np.full(257, 1 - e, dtype)
    np.testing.assert_array_equal((tensor.lazy(u) * v + dtype(-1)).eval(), np.zeros_like(u))
    mixed = (tensor.lazy(u)*v + np.float64(-1)).eval()
    assert mixed.dtype == np.float64
    np.testing.assert_array_equal(mixed, (u*v).astype("f8")-1)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("axes", [0, -2, (2, 0), (0, 1), None, ()])
@pytest.mark.parametrize("keep", [True, False])
def test_reduce(dtype, axes, keep):
    x = np.random.default_rng(88).uniform(.98, 1.01, (7,9,11)).astype(dtype)[::2,:,::-1].transpose(1,2,0)
    for name in ("sum", "mean", "prod", "min", "max", "norm"):
        ref = np.sqrt(np.sum(x*x, axis=axes, keepdims=keep)) if name == "norm" else (
            getattr(np,name)(x, axis=axes, keepdims=keep))
        y = getattr(tensor,name)(x, axis=axes, keepdims=keep)
        assert y.dtype == dtype and y.shape == ref.shape
        np.testing.assert_allclose(y, ref, rtol=40*np.finfo(dtype).eps)
    out = np.empty(np.shape(ref)+(2,), dtype=dtype)[...,1]
    assert tensor.sum(x, axes, keepdims=keep, out=out) is out
    np.testing.assert_array_equal(out, tensor.sum(x, axes, keepdims=keep))


def test_reduce_edges():
    a = np.empty((0,3))
    np.testing.assert_array_equal(tensor.sum(a, 0), np.zeros(3))
    np.testing.assert_array_equal(tensor.prod(a, 0), np.ones(3))
    assert np.isnan(tensor.mean(a)) and tensor.norm(a) == 0 and tensor.min(a,1).size == 0
    for axis in (0, (1,-1), -3):
        with pytest.raises(core.ShapeError):
            tensor.min(a, axis)
    assert tensor.sum(np.float32(23)) == 23
    m = np.finfo(float).max
    assert tensor.mean([m, m]) == m
    assert np.isnan(tensor.min([np.nan, 1.])) and np.isnan(tensor.max([2.,np.nan]))
    assert np.isinf(tensor.norm([np.inf, np.nan]))
    a = np.tile([1.e200,1.,-1.e200,5.e-324,8.,-8.], (513, 1))
    with core.execution(threads=4,grain=1):
        y = tensor.sum(a[:, ::-1], -1)
    assert all(t == math.fsum(a[0]) for t in y)
    with core.execution(threads=1):
        np.testing.assert_array_equal(tensor.sum(a, axis=1), y)
    np.testing.assert_array_equal(tensor.sum(tensor.lazy(a)+a, axis=1), 2*y)
    assert tensor.sum(np.broadcast_to(np.array(1.), (3,4,5))) == 60


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_complex(dtype):
    x = np.array([[1+2j, -2-1j, 4j], [4+5j, -1j, 2-2j]], dtype=dtype)[:,::-1]
    y = x[0]
    tol = np.finfo(dtype).eps*10
    for op in ("sqrt", "exp", "log", "sin", "cos", "conj", "abs", "angle"):
        np.testing.assert_allclose(getattr(cx,op)(x), getattr(np,op)(x), rtol=tol, atol=tol)
    for op in ("add", "subtract", "multiply", "divide"):
        np.testing.assert_allclose(getattr(cx,op)(x,y), getattr(np,op)(x,y), rtol=tol)
    for op in ("sum", "mean", "prod"):
        np.testing.assert_allclose(getattr(tensor,op)(x,1), getattr(np,op)(x,1), rtol=tol)
    np.testing.assert_allclose(cx.dot(x[1], y), np.dot(x[1], y))
    np.testing.assert_allclose(cx.vdot(x,x), np.vdot(x,x))
    np.testing.assert_allclose(cx.matmul(x,x.T), x@x.T)
    np.testing.assert_array_equal((tensor.lazy(x)*np.conj(tensor.lazy(y))).eval(), x*y.conj())
    for v in (x, tensor.lazy(x)):
        with pytest.raises(TypeError, match="real inputs required"):
            tensor.max(v)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_tiled_sums(dtype):
    gen = np.random.default_rng(1567)
    for n in (63, 64, 1025, 4096, 4097):
        x = gen.normal(size=(n, 19)).astype(dtype)
        x[0, 3], x[-1, 3] = 1.e20, -1.e20
        expected = np.array([math.fsum(col) for col in x.T], dtype=dtype)
        for a in (x, x[::-1]):
            np.testing.assert_array_equal(tensor.sum(a, 0), expected)
            np.testing.assert_array_equal(tensor.sum(a.T, 1), expected)
    a = gen.normal(size=(13, 8, 257)).astype(dtype)[::-1]
    ref = np.array([math.fsum(a[:,i,:].flat) for i in range(8)], dtype=dtype)
    np.testing.assert_array_equal(tensor.sum(a, (0,2)), ref)
    x = np.broadcast_to(np.arange(20, dtype=dtype), (257, 20))
    np.testing.assert_array_equal(tensor.sum(x, 0), 257*x[0])


def test_no_contraction_in_parallel():
    n = 262147
    eps = np.finfo(float).eps
    a, b, c = (np.full(n, v) for v in (1. + eps, 1. - eps, -1.))
    with core.execution(threads=4, grain=1024):
        result = (tensor.lazy(a)*b + c).eval(out=c)
    assert result is c
    np.testing.assert_array_equal(c, np.zeros_like(c))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_reverse_broadcast_and_tail(dtype):
    x = np.linspace(.01, .99, 4219, dtype=dtype)[::-1]
    y = np.linspace(.1, .9, 4219, dtype=dtype)[::-1]
    z = np.array([[.25],[.75]], dtype=dtype)
    out = np.empty((2, x.size), dtype=dtype)
    assert arithmetic.multiply_add(x, y, z, out=out) is out
    np.testing.assert_array_equal(out, x*y+z)
    np.testing.assert_array_equal(elementary.log(x), elementary.log(x.copy()))
    np.testing.assert_array_equal(arithmetic.subtract(x,y), x-y)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_extrema(dtype):
    x = np.random.default_rng(51).normal(size=(23, 257)).astype(dtype)
    for n in (31, 32, 33, 63, 64, 257):
        v = x.ravel()[:n*21].reshape(21,n).copy()
        v[0,0], v[1,11], v[2,-1] = np.nan, np.nan, np.nan
        v[3,2], v[4,2] = np.inf, -np.inf
        v[5], v[6] = 1., -1.
        v[5,1], v[5,-4], v[6,1], v[6,-4] = 0., -0., -0., 0.
        for op in (tensor.min, tensor.max):
            with core.execution(simd="scalar"):
                ref = op(v, -1)
            result = op(v,-1)
            np.testing.assert_array_equal(result, ref)
            np.testing.assert_array_equal(np.signbit(result[5:]), np.signbit(ref[5:]))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_scalar_multiplier(dtype):
    x = np.linspace(-3, 2, 101, dtype=dtype)
    z = x.copy()
    y = np.array([[.5], [-3.125], [1.25]], dtype=dtype)
    for a, b in ((x, y), (y, x)):
        np.testing.assert_array_equal(arithmetic.multiply_add(a, b, z), a*b+z)
    assert tensor.sum(x).dtype == dtype
    assert tensor.sum(x.reshape(1, -1)) == tensor.sum(x, 0)
    assert tensor.sum(np.empty((0,5), dtype=dtype)) == 0.
