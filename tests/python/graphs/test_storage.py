"""Bindings, temporary lifetimes and mixed result types across CPU tile boundaries."""

from concurrent.futures import ThreadPoolExecutor
import warnings

import numpy as np
import pytest

from radix import arithmetic as ar, core, elementary as el, tensor as t


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("n", [1, 15, 2047, 2048, 2049, 4113])
def test_mixed_tile_lifetimes(dtype, n):
    rng = np.random.default_rng(37 + n)
    a = rng.uniform(-5, 5, (3, n)).astype(dtype)
    b = rng.uniform(1, 2, (3, 2 * n)).astype(dtype)[:, ::-2]
    c = rng.uniform(-1, 1, (3, 1)).astype(dtype)
    m = rng.choice(np.array([0, 2, 255], dtype=np.uint8), (3, n)).view(np.bool_)
    # Same operands repeated, a gathered mask, a broadcast scalar per row,
    # paired instructions, and exports both before and after their last use.
    x, y = t.lazy(a), t.lazy(b)
    u = ar.where(t.lazy(m), x + c, y - c)
    v = (u * u + x) - y
    mant, exp = el.frexp(v)
    q, r = ar.divmod(v, y)
    sin, cos = el.sincos(u)
    p = t.plan((v, exp, mant, el.ldexp(mant, exp), r, q, cos, sin, v + v, x), device="cpu")
    for step in (1, 4):
        with core.execution(threads=step, grain=1):
            values = p()
        ref = np.where(m, a + c, b - c)
        w = (ref * ref + a) - b
        h, e = np.frexp(w)
        j, k = ar.divmod(w, b)
        s, z = el.sincos(ref)
        for actual, expected in zip(values, (w, e, h, w, k, j, z, s, w + w, a), strict=True):
            assert actual.dtype == expected.dtype
            np.testing.assert_array_equal(actual, expected)
        values[-1].fill(777)
        assert not np.any(a == 777)
        a *= dtype(-.75)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_repeated_register_and_independent_exports(dtype):
    a = np.arange(4103, dtype=np.float64).astype(dtype)
    x = t.lazy(a[::-1])
    u = (x + x) * (x - dtype(1))
    v = u + u
    p = t.plan((u, u, v, v - x), device="cpu")
    first, second, double, last = p()
    y = a[::-1]
    ref = (y + y) * (y - dtype(1))
    np.testing.assert_array_equal(first, ref)
    first.fill(0)
    np.testing.assert_array_equal(second, ref)
    np.testing.assert_array_equal(double, ref + ref)
    np.testing.assert_array_equal(last, (ref + ref) - y)


def test_borrowed_cpu_plan_rechecks_mutable_numpy_layout():
    x = np.arange(64, dtype="f8")
    p = t.plan(t.lazy(x) + x, device="cpu")
    x.resize((8, 8))
    with pytest.raises(core.ShapeError):
        p()
    x.resize((64,))
    with pytest.raises(TypeError):
        p(x.view("i8"))
    x.setflags(align=False)
    np.testing.assert_array_equal(p(), x + x)
    x.setflags(align=True)
    y = np.arange(64, dtype="f8").reshape(8, 8)
    q = t.plan(t.lazy(y) * y, device="cpu")
    np.testing.assert_array_equal(q(y.T), y.T * y.T)


def test_host_binding_checks_dtype_address_and_alignment_after_plan():
    x = np.arange(44, dtype=np.float64)
    p = t.plan(t.lazy(x) + x, device="cpu")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        x.dtype = np.int64
        with pytest.raises(TypeError, match="dtype"):
            p()
        x.dtype = np.float64
        x.dtype = np.dtype(np.float64).newbyteorder("S")
        with pytest.raises(TypeError, match="dtype"):
            p()
        x.dtype = np.float64
    # Permit reallocation despite the live plan, restore the logical shape
    # and give the new storage distinct values. The plan must read them.
    x.resize((1 << 18,), refcheck=False)
    x.resize((44,), refcheck=False)
    x[:] = np.linspace(5.5, 7.75, x.size)
    np.testing.assert_array_equal(p(), x + x)
    x.setflags(align=False)
    q = t.plan(t.lazy(x) - x, device="cpu")
    np.testing.assert_array_equal(q(), x - x)


@pytest.mark.parametrize("dtype", ["f4", "f8", "c8", "c16"])
def test_shared_plan_concurrent_calls_and_slices(dtype):
    x = np.arange(7 * 2051, dtype=np.float64).astype(dtype).reshape(7, 2051)
    y = x[:, :1] * .5
    a, b = t.lazy(x[:, ::-1]), t.lazy(y)
    v = a - b
    p = t.plan((v, v + b, v * a), device="cpu")

    def run(_):
        with core.execution(threads=2, grain=1):
            return tuple(w[1:, ::3] for w in p())

    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(run, range(10)))
    del p, a, b, v
    shifted = x[:, ::-1] - y
    ref = shifted, shifted + y, shifted * x[:, ::-1]
    for row in results:
        for arr, expected in zip(row, ref, strict=True):
            core.clear_cache()
            np.testing.assert_array_equal(arr, expected[1:, ::3])
            arr.fill(-1)


def test_bound_empty_scalar_and_noncanonical_masks():
    a = np.arange(0, dtype=np.float32).reshape(2, 0, 3)
    x = t.lazy(a)
    scalar = t.lazy(np.asarray(1.5))
    mask = np.array([0, 2, 0, 255], dtype=np.uint8).view(np.bool_)
    p = t.plan((x + x, scalar + scalar, ar.logical_not(t.lazy(mask))), device="cpu")
    empty, total, flags = p()
    assert empty.shape == a.shape and empty.dtype == a.dtype
    assert total == 3. and type(total) is float
    np.testing.assert_array_equal(flags, np.logical_not(mask))


@pytest.mark.parametrize("dtype,word", [(np.float32, "u4"), (np.float64, "u8")])
@pytest.mark.parametrize("n", [1, 31, 2048, 2049, 4097, 65539])
def test_real_contiguous_dispatch_keeps_separate_rounding(dtype, word, n):
    eps = np.finfo(dtype).eps
    # A fused multiply-add would return -eps**2 at every fourth position.
    a = np.resize(np.array([1 + eps, -0., 0., 3.], dtype), n)
    b = np.resize(np.array([1 - eps, .75, -1., -3.], dtype), n)
    c = np.resize(np.array([-1., -0., -0., 7.], dtype), n)
    x, y, z = map(t.lazy, (a, b, c))
    product = x * y
    separate = t.plan(product + z, device="cpu")
    destination = np.empty_like(a)
    into = t.plan(product + z, out=destination, device="cpu")
    # A repeated use or exported product must not be optimized away.
    both = t.plan((product, product + z, product + product), device="cpu")
    unary = t.plan(el.sin(x), device="cpu")
    for threads in (1, 4):
        with core.execution(threads=threads, grain=1):
            expected = a * b + c
            np.testing.assert_array_equal(separate().view(word), expected.view(word))
            assert into() is destination
            np.testing.assert_array_equal(destination.view(word), expected.view(word))
            for actual, ref in zip(both(), (a * b, expected, a * b + a * b), strict=True):
                np.testing.assert_array_equal(actual.view(word), ref.view(word))
            np.testing.assert_array_equal(unary().view(word), el.sin(a).view(word))


@pytest.mark.parametrize("dtype,word", [(np.float32, "u4"), (np.float64, "u8")])
@pytest.mark.parametrize("stride", [1, -1, 2])
def test_combined_product_inside_tile_program(dtype, word, stride):
    # Extra temporary variables on both sides of the product force the
    # interpreter path. The two reads of u must share one scratch slot.
    n = 5 * 2048 + 3
    eps = np.finfo(dtype).eps
    a = np.resize(np.array([1 + eps, -0., 0., 3., -5.], dtype), n * abs(stride))[::stride]
    b = np.resize(np.array([1 - eps, .75, -1., -3., 7.], dtype), n)
    c = np.resize(np.array([-1., -0., -0., 7., -4.], dtype), n)
    x, y, z = map(t.lazy, (a, b, c))
    u = -(-x)
    v = u * y + z
    chain = t.plan((v, v * v + v, (u * u + z) - x), device="cpu")
    expected = a * b + c
    for threads in (1, 3):
        with core.execution(threads=threads, grain=1):
            results = chain()
        for actual, ref in zip(results, (expected, expected * expected + expected, a * a + c - a), strict=True):
            np.testing.assert_array_equal(actual.view(word), ref.view(word))


@pytest.mark.parametrize("dtype,word", [(np.float32, "u4"), (np.float64, "u8")])
@pytest.mark.parametrize("offset", [0, 1, 2048, -2049])
def test_combined_product_checks_output_overlap(dtype, word, offset):
    n = 3 * 2048 + 7
    rng = np.random.default_rng(93)
    base = rng.uniform(-2, 2, n + abs(offset)).astype(dtype)
    x = base[max(0, -offset):max(0, -offset) + n]
    out = base[max(0, offset):max(0, offset) + n]
    y, z = rng.uniform(-2, 2, (2, n)).astype(dtype)
    a, b, c = map(t.lazy, (x, y, z))
    expr = (a - b) * (a + b) + c
    if offset:
        before = base.copy()
        for call in (t.plan, t.evaluate):
            with pytest.raises(core.ShapeError, match="overlapping"):
                call(expr, out=out, device="cpu")
            np.testing.assert_array_equal(base.view(word), before.view(word))
        return
    plan = t.plan(expr, out=out, device="cpu")
    for threads in (3, 1, 4):
        expected = (x - y) * (x + y) + z
        with core.execution(threads=threads, grain=1):
            assert plan() is out
        np.testing.assert_array_equal(out.view(word), expected.view(word))


@pytest.mark.parametrize("dtype", ["c8", "c16"])
@pytest.mark.parametrize("reverse", [False, True])
def test_partial_complex_element_stride(dtype, reverse):
    dt = np.dtype(dtype)
    step = dt.itemsize // 2
    raw = np.arange(68, dtype=f"f{step}")
    a = np.ndarray((67,), dtype=dt, buffer=raw, strides=(step,))
    if reverse:
        a = a[::-1]
    assert a.flags.aligned and abs(a.strides[0]) == step
    expr = t.lazy(a) + a
    plan = t.plan(expr, device="cpu")
    for scale in (1, 3):
        raw *= scale
        np.testing.assert_array_equal(plan(), a + a)
        np.testing.assert_array_equal(t.evaluate(expr), a + a)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_bound_plan_outputs_use_current_inputs_and_delayed_writes(dtype):
    x = np.arange(35, dtype=dtype).reshape(5, 7)
    y = x.copy() + 1
    src = t.lazy(x)
    storage = np.full((7, 10), -1, dtype=dtype)
    view = storage[:, ::-2].T
    mask = np.empty_like(x, dtype=bool)
    total = np.empty((), dtype=dtype)
    plan = t.plan((src + y, src - y, ar.isfinite(src), src.sum(), src),
                  device="cpu", out=(x, view, mask, total, None))
    for _ in range(2):
        before = x.copy()
        a, b, flags, scalar, original = plan()
        assert a is x and b is view and flags is mask and scalar is total
        np.testing.assert_array_equal(a, before + y)
        np.testing.assert_array_equal(b, before - y)
        np.testing.assert_array_equal(original, before)
        assert flags.all() and scalar == before.sum()
        assert np.all(storage[:, ::2] == -1)
        assert not np.shares_memory(original, x)
        y += 2


def test_bound_plan_checks_every_destination_before_any_write():
    x = np.arange(12, dtype=np.float64)
    a = np.full_like(x, -1)
    b = np.full_like(x, -2)
    plan = t.plan((t.lazy(x) + x, t.lazy(x) * x), device="cpu", out=(a, b))
    b.setflags(write=False)
    with pytest.raises(ValueError, match="read-only"):
        plan()
    b.setflags(write=True)
    b.resize((3, 4))
    with pytest.raises(core.ShapeError):
        plan()
    b.resize(x.shape)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        b.dtype = np.int64
        with pytest.raises(TypeError):
            plan()
        b.dtype = np.float64
    assert np.all(a == -1) and np.all(b == -2)
    b.resize((1 << 18,), refcheck=False)
    b.resize(x.shape, refcheck=False)
    out = plan()
    assert out[0] is a and out[1] is b
    np.testing.assert_array_equal(a, x + x)
    np.testing.assert_array_equal(b, x * x)


def test_bound_plan_preserves_zero_dimensional_out():
    a = t.lazy(np.arange(5, dtype=np.float32))
    out = np.empty((), np.float32)
    plan = t.plan(a.sum(), out=out, device="cpu")
    assert plan() is out and out.item() == 10
    assert plan(out=None) == 10.
    out.fill(-1)
    results = t.plan((a.sum(), a.sum()), device="cpu", out=(None, out))()
    assert type(results[0]) is float and results[0] == 10.
    assert results[1] is out and out.item() == 10
