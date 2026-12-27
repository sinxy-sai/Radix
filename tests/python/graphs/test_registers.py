"""Native register, view, precision review and CUDA dispatch contracts."""
import numpy as np
import pytest

from radix import arithmetic as ar, complex as cx, core, elementary as el, gpu, linalg, tensor as t
from radix._core import core as native
from radix._expression import Expression, FRONTENDS, OPS, _lower

from ._devices import on_device


def test_catalogue_and_typed_registers():
    assert set(FRONTENDS) == set(OPS)
    f, b, i = map(np.dtype, ("f4", "?", "i4"))
    steps = [("isfinite", f, 0, 0, 0), ("where", f, 1, 0, 0),
             ("exponent", f, 2, 2, 2), ("ldexp", f, 2, 3, 2)]
    program = native.TypedProgram([f], steps, [1, 3, 4])
    assert program.types == (f, b, f, i, f)
    assert program.outputs == [1, 3, 4]
    for bad in [("where", f, 0, 0, 0), ("ldexp", f, 0, 1, 0),
                ("add", f, 1, 0, 0), ("cast", f, 2, 0, 0)]:
        with pytest.raises(core.ShapeError):
            native.TypedProgram([f], [steps[0], bad], [2])
    with pytest.raises(core.ShapeError):
        native.TypedProgram([f], [], [1])
    for name, (api, complex_api, _) in FRONTENDS.items():
        if api != "internal":
            assert name in (el if api == "elementary" else ar).__all__
        if complex_api:
            assert name in cx.__all__


def test_exponent_saturation():
    # A premature cast to int32 wraps these to zero.
    x = np.array([1., -1.], "f4")
    y = np.array([2**40, -2**40], "i8")
    for device in ("cpu", *gpu.devices()):
        r = el.ldexp(x, y, device=device)
        assert np.isposinf(r[0]) and r[1] == 0 and np.signbit(r[1])


@pytest.mark.parametrize("d", [None, *gpu.devices()], ids=lambda d: getattr(d, "backend", "cpu"))
def test_borrowed_tuple_outputs(d):
    def array(a):
        return gpu.asarray(a, device=d) if d is not None else a.copy()

    def read(a):
        return a.numpy() if d is not None else a

    x = np.arange(6, dtype="f4")
    a, b = array(x), array(x + 10)
    left, right = t.evaluate((t.lazy(a), t.lazy(b)), out=(b, a))
    assert left is b and right is a
    np.testing.assert_array_equal(read(b), x)
    np.testing.assert_array_equal(read(a), x + 10)

    for reverse in (False, True):
        storage = array(x)
        roots = (t.lazy(a[1:]), t.lazy(storage[:-1]))
        outputs = (storage[1:], None)
        if reverse:
            roots, outputs = roots[::-1], outputs[::-1]
        results = t.evaluate(roots, out=outputs)
        np.testing.assert_array_equal(read(results[0 if reverse else 1]), x[:-1])
        np.testing.assert_array_equal(read(storage[1:]), x[1:] + 10)


def test_gpu_conversion_boundary():
    host = np.array([2., 3.], dtype=np.float16)
    source = t.lazy(host).astype(np.float32)
    inputs, program = _lower((source,), 0)
    assert inputs[0] is host and program.types[0] == np.dtype(np.float32)
    intermediate = (source + np.float32(.25)).astype(np.float16, casting="unsafe")
    for result in (el.sin(intermediate), intermediate.astype(np.float32)):
        with pytest.raises(TypeError, match="GPU storage"):
            _lower((result,), 0)


def test_shared_register_across_precisions(monkeypatch):
    # Inspect lowering independently of the presence of an FP64 device.
    monkeypatch.setattr(gpu, "_coerce", lambda a, device, dtype: np.asarray(a, dtype=dtype))
    x = np.arange(3, dtype="f4")
    shared = t.lazy(x) + x
    wide = shared + np.float64(.25)
    for roots in ((shared, wide), (wide, shared)):
        inputs, plan = _lower(roots, 0)
        assert len(inputs) == 2
        assert plan.types[2:] == tuple(map(np.dtype, ("f4", "f8", "f8")))
        assert plan.outputs == ([2, 4] if roots[0] is shared else [4, 2])


@on_device
def test_direct_views_and_aliases(d):
    a = np.arange(30, dtype="f4").reshape(5, 6)
    x = gpu.asarray(a, device=d)
    src = x[::-2, 1::2].T
    dst = gpu.zeros((3, 6), "f4", device=d)[:, 1::2].T[::-1]
    before = gpu.statistics(d)
    assert ar.add(src, src[0], out=dst) is dst
    after = gpu.statistics(d)
    assert after.launches == before.launches + 1
    assert (after.copies, after.read_bytes) == (before.copies, before.read_bytes)
    expected = a[::-2, 1::2].T
    np.testing.assert_array_equal(dst.numpy(), expected + expected[0])
    before = gpu.statistics(d)
    ar.add(x, x, out=x)
    assert gpu.statistics(d).copies == before.copies
    ar.add(x[:, :-1], x[:, :-1], out=x[:, 1:])
    assert gpu.statistics(d).copies == before.copies + 1
    a *= 2
    a[:, 1:] = a[:, :-1] * 2
    np.testing.assert_array_equal(x.numpy(), a)
    with pytest.raises(ValueError):
        ar.add(x, x, out=x.broadcast_to(x.shape))
    empty = x[:0, ::-1]
    assert ar.add(empty, empty, out=empty) is empty


@on_device
def test_shared_typed_outputs(d):
    host = np.array([0., -0., 1.25, -.5, np.inf, np.nan], "f4")
    x = gpu.asarray(host, device=d)
    a = t.lazy(x)
    finite = ar.isfinite(a)
    y = ar.where(finite, a, np.float32(0))
    mantissa, exponent = el.frexp(y)
    s, c = el.sincos(y)
    before = gpu.statistics(d)
    mask, e, restored, sn, cs = t.evaluate((finite, exponent, el.ldexp(mantissa, exponent), s, c))
    after = gpu.statistics(d)
    assert after.launches == before.launches+1
    assert after.copies == before.copies and after.read_bytes == before.read_bytes
    assert mask.dtype == np.bool_ and e.dtype == np.int32
    clean = np.where(np.isfinite(host), host, np.float32(0))
    np.testing.assert_array_equal(mask.numpy(), np.isfinite(host))
    np.testing.assert_array_equal(e.numpy(), np.frexp(clean)[1])
    np.testing.assert_array_equal(restored.numpy().view("u4"), clean.view("u4"))
    np.testing.assert_allclose(sn.numpy(), np.sin(clean), atol=2e-6)
    np.testing.assert_allclose(cs.numpy(), np.cos(clean), atol=2e-6)
    # Both results must read the original x before the first output replaces it.
    other = gpu.empty(x.shape, "f4", device=d)
    t.evaluate((y, -y), out=(x, other))
    np.testing.assert_array_equal(x.numpy().view("u4"), clean.view("u4"))
    np.testing.assert_array_equal(other.numpy().view("u4"), (-clean).view("u4"))
    with pytest.raises(core.ShapeError):
        t.evaluate((y, -y), out=(x, x[::-1]))


@on_device
def test_component_and_precision_boundaries(d):
    x = gpu.asarray(np.array([-1., -4., 9.], "f4"), device=d)
    a = t.lazy(x)
    z = cx.sqrt(a)
    before = gpu.statistics(d)
    r = (cx.real(z) + cx.imag(z)).eval()
    after = gpu.statistics(d)
    assert after.launches == before.launches + 1 and r.dtype == np.float32
    np.testing.assert_array_equal(r.numpy(), [1., 2., 3.])
    if d.fp64:
        u, v = (gpu.asarray(np.array([1 + sign*2**-23], "f4"), device=d) for sign in (-1, 1))
        w = np.array([-1.], "f8")
        np.testing.assert_array_equal(ar.multiply_add(u, v, w).numpy(), [-2**-46])
        np.testing.assert_array_equal((t.lazy(u)*v + w).eval().numpy(), [0.])
        y = t.lazy(u)*v
        narrow, wide = t.evaluate((y, y.astype("f8") + w))
        np.testing.assert_array_equal(narrow.numpy(), [1.])
        np.testing.assert_array_equal(wide.numpy(), [0.])
        np.testing.assert_array_equal((t.lazy(u).astype("f8")*v + w).eval().numpy(), [-2**-46])


@on_device
def test_reduce_views_and_review(d):
    x = np.array([[1., 2., 3., 4.], [np.inf, 4., 5., 6.], [7., 8., 9., 10.]], "f4")
    a = gpu.asarray(x, device=d)[::-1, ::-2]
    dst = gpu.empty((3,), "f4", device=d)
    before = gpu.statistics(d)
    assert a.sum(axis=1, out=dst) is dst
    after = gpu.statistics(d)
    assert after.copies == before.copies and after.host_reviews == before.host_reviews+1
    assert after.read_bytes > before.read_bytes
    np.testing.assert_array_equal(dst.numpy(), x[::-1, ::-2].sum(axis=1))
    # An infinity forces replay from the reversed input's absolute offsets.
    v = gpu.asarray(x, device=d)[::-1, ::-1]
    before = gpu.statistics(d)
    np.testing.assert_array_equal(v.sum(axis=1), x[::-1].sum(axis=1))
    assert gpu.statistics(d).replayed > before.replayed
    mask = gpu.asarray(x > 4, device=d)[::-1, ::-2]
    before = gpu.statistics(d)
    np.testing.assert_array_equal(mask.any(axis=1), (x[::-1, ::-2] > 4).any(axis=1))
    np.testing.assert_array_equal(mask.all(axis=0), (x[::-1, ::-2] > 4).all(axis=0))
    after = gpu.statistics(d)
    assert after.launches == before.launches + 2 and after.copies == before.copies
    assert mask[:0].all() and not mask[:0].any()
    assert gpu.explain("sum", device=d).review == "finalize"
    assert gpu.explain("matmul", device=d).review == "conditional"


@on_device
def test_fixed_and_generated_dispatch(d):
    x = np.resize(np.array([1-2**-23, 1+2**-23], "f4"), 16385)
    a = gpu.asarray(x, device=d)
    b = gpu.asarray(np.full_like(x, 1+2**-23), device=d)
    c = gpu.asarray(np.full_like(x, -1.), device=d)
    before = gpu.statistics(d)
    separate = ar.multiply_add(a, b, c)
    fused = ar.fma(a, b, c)
    dot = linalg.dot(a, b)
    after = gpu.statistics(d)
    assert after.static_launches - before.static_launches == (3 if after.cuda_static else 0)
    assert separate.numpy()[0] == 0 and fused.numpy()[0] == -2**-46
    assert dot == np.float32(np.sum(x.astype("f8") * (1+2**-23)))
    generated = (t.lazy(a)*b+c).eval()
    assert gpu.statistics(d).static_launches == after.static_launches
    np.testing.assert_array_equal(generated.numpy(), separate.numpy())


@on_device
@pytest.mark.parametrize("dtype", ["f4", "c8", "f8", "c16"])
def test_advertised_operations_compile_and_run(d, dtype):
    """Batch the catalogue into small kernels, staying under Metal's buffer limit."""
    if dtype in ("f8", "c16") and not d.fp64:
        pytest.skip("no FP64")
    a = gpu.asarray(np.array([.25, .5, .75], dtype), device=d)
    b = gpu.asarray(np.array([.125, .75, .5], dtype), device=d)
    condition = t.lazy(gpu.asarray([True, False, True], device=d))
    exponent = t.lazy(gpu.asarray(np.array([-3, 0, 4], "i4"), device=d))
    roots = []
    for op, (arity, domain, rule) in OPS.items():
        if op == "abs" and dtype.startswith("c"):
            assert d.supports("abs", dtype) and d.supports("complex.abs", dtype)
            assert not d.supports("arithmetic.abs", dtype)
            roots.append(abs(t.lazy(a)))
            continue
        if rule == "logical":
            if dtype != "f4":
                continue
            assert d.supports(op, "?")
            args = [condition, condition]
        else:
            expected = (domain != ("real" if dtype.startswith("c") else "complex") and
                        (op != "divide" or dtype != "f4" or d.accurate_divide))
            assert d.supports(op, dtype) == expected, op
            if not expected:
                continue
            args = [condition, a, b] if op == "where" else [a, exponent] if op == "ldexp" else [a, b, a]
        roots.append(Expression(op, *args[:arity]))
    for pos in range(0, len(roots), 12):
        batch = tuple(roots[pos:pos+12])
        for root, result in zip(batch, t.evaluate(batch)):
            assert result.dtype == root.dtype and result.numpy().shape == root.shape
