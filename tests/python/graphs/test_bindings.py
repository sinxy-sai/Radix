"""Reusable multi-shape plans, bounded precision review and dynamic view bindings."""
import numpy as np
import pytest

from radix import complex as cx, core, gpu, linalg, tensor as t

from ._devices import array, host, on_backend, on_device


@on_backend
def test_multiple_domains_and_shared_products(d):
    h = np.arange(1, 17, dtype="f4").reshape(4, 4)
    a = array(h, d)
    if d != "cpu":
        before = gpu.statistics(d)
    u = t.lazy(a) + a
    y = u @ u
    col = y.sum(axis=-1, keepdims=True)
    row = y.mean(axis=0)
    p = t.plan((u, y, col, row, row+col, t.dot(row, row), linalg.matvec(u, row)))
    assert p.operations == ("add", "matmul", "sum", "mean", "add", "dot", "matvec")
    assert len(p.inputs) == 1
    assert p.output_shapes == ((4, 4), (4, 4), (4, 1), (4,), (4, 4), (), (4,))
    assert p.mappings[4] == ((0, 1), (1, 0))
    if d != "cpu":
        assert before == gpu.statistics(d)
        assert p.read_bytes == sum(b.read_bytes for b in p.blocks)
    for values in (a, a[::-1].T):
        x = 2 * host(values)
        z = x @ x
        c, r = z.sum(-1, keepdims=True), z.mean(0)
        expected = x, z, c, r, r+c, r@r, x@r
        for v, ref in zip(p.execute(values), expected):
            np.testing.assert_equal(host(v), ref)


@on_backend
def test_rebind_without_retracing(d, monkeypatch):
    from radix import _planning

    h = np.arange(16, dtype="f4").reshape(4, 4)
    x = array(h, d)
    same = t.lazy(x) + x
    plan = t.plan(same @ same)
    assert plan.operations == ("add", "matmul")
    monkeypatch.setattr(_planning, "_lower", lambda *a, **k: pytest.fail("graph was retraced"))
    if d != "cpu":
        before = gpu.statistics(d)
    result = plan()
    if d != "cpu":
        after = gpu.statistics(d)
        assert after.launches - before.launches == 2
        assert after.read_bytes - before.read_bytes == plan.read_bytes
    np.testing.assert_equal(host(result), (2*h) @ (2*h))
    dst = array(np.zeros((4, 8), "f4"), d)[:, 1::2]
    rebound = plan.bind(x.T, out=dst)
    assert rebound.execute() is dst
    np.testing.assert_equal(host(dst), (2*h.T) @ (2*h.T))
    expected = (2*h) @ (2*h)
    alias = plan.bind(out=x)
    if d != "cpu":
        assert alias.staged_outputs == (0,)
    assert alias() is x
    np.testing.assert_equal(host(x), expected)
    np.testing.assert_equal(host(plan()), (2*expected) @ (2*expected))


@on_backend
def test_rejection_precedes_execution(d):
    a = array(np.ones((64, 1), "f4"), d)
    u = t.lazy(a) + a
    p = t.plan(u.sum(0))
    if d != "cpu":
        before = gpu.statistics(d)
    with pytest.raises(core.ShapeError):
        t.matmul(u, u)
    with pytest.raises(core.ShapeError):
        t.dot(u, u)
    with pytest.raises(core.ShapeError):
        u.sum((1, -1))
    with pytest.raises(core.ShapeError):
        p(a.T)
    with pytest.raises(TypeError):
        p(np.ones((64, 1), "f8"))
    with pytest.raises(core.ShapeError):
        p(out=a)
    if d != "cpu":
        assert before == gpu.statistics(d)


@on_backend
def test_compact_mixed_precision_broadcast(d):
    if d != "cpu" and not d.fp64:
        pytest.skip("needs FP64")
    a = array(np.array([1+2**-23], "f4"), d)
    large = (1024, 1024)
    b = array(np.array([2.], "f8"), d)
    b = np.broadcast_to(b, large) if d == "cpu" else b.broadcast_to(large)
    u = t.lazy(a) * a
    p = t.plan(u + b)
    assert p.shapes == ((1,), large, (1,), (1,), large)
    assert p.mappings[-1][0] == (0, 0)
    if d != "cpu":
        assert p.temporary_bytes == 12
    np.testing.assert_equal(host(p()), 3+2**-22)


@on_backend
def test_reduction_types_and_empty_inputs(d):
    h = np.array([[3, -4, 0], [5, -12, 0]], "f4")
    a = t.lazy(array(h, d))
    mask = a < np.float32(0)
    roots = (a.prod(0), a.min(-1), a.max(-1), a.norm(1), mask.any(1), mask.all(0), a.sum(()))
    refs = (h.prod(0), h.min(1), h.max(1), [5, 13], (h < 0).any(1), (h < 0).all(0), h)
    for value, ref in zip(t.evaluate(roots), refs):
        np.testing.assert_equal(host(value), ref)
    left = t.lazy(array(np.empty((2, 0), "f4"), d))
    right = t.lazy(array(np.empty((0, 3), "f4"), d))
    values = t.evaluate(((-left).sum(1), left.prod(1), left @ right))
    for value, ref in zip(values, (np.zeros(2), np.ones(2), np.zeros((2, 3)))):
        np.testing.assert_equal(host(value), ref)
    with pytest.raises(core.ShapeError):
        left.min(1)


@on_backend
def test_norm_scaled_triples_and_specials(d):
    # Scaling by 12 on a float-only device previously lost one ULP.
    scales = np.ldexp(np.ones(5, "f4"), [-126, -65, 0, 65, 124]).astype("f4")
    pairs = scales[:, None] * np.array([[5, -12]], "f4")
    expected = scales * 13
    for h in (pairs, pairs.view("c8")):
        x = array(h, d)[::-1, ::-1]
        np.testing.assert_equal(host(t.norm(x, axis=1)), expected[::-1])
        np.testing.assert_equal(host(t.plan(t.lazy(x).norm(-1))()), expected[::-1])

    h = np.array([[0., -0.], [np.nan, 1], [np.nan, -np.inf],
                  [np.finfo("f4").max, 0]], "f4")
    values = host(t.plan(t.lazy(array(h, d)).norm(1))())
    assert values[0] == 0 and not np.signbit(values[0])
    assert np.isnan(values[1]) and np.isposinf(values[2])
    assert values[3] == h[3, 0]


@on_backend
def test_complex_and_conjugated_products(d):
    h = np.array([[3+4j, 0], [0, 5-12j]], "c8")
    x = t.lazy(array(h, d))
    v = x.sum(axis=1)
    plan = t.plan((x.norm(-1, keepdims=True), cx.vdot(x, x), cx.dot(v, v), cx.matmul(x, x)))
    assert plan.types[plan.outputs[0]] == np.dtype("f4")
    refs = ([[5], [13]], np.vdot(h, h), h.sum(1) @ h.sum(1), h @ h)
    for value, ref in zip(plan(), refs):
        np.testing.assert_equal(host(value), ref)


@on_device
def test_offsets_and_signed_strides_are_runtime_arguments(d):
    h = np.arange(64, dtype="f4")
    a = gpu.asarray(h, device=d)
    p = t.plan(-t.lazy(a[:16]))
    before = gpu.statistics(d)
    for i in range(6):
        x = a[i:i+16] if i % 2 else a[i:i+32:2][::-1]
        ref = h[i:i+16] if i % 2 else h[i:i+32:2][::-1]
        np.testing.assert_equal(p(x).numpy(), -ref)
    assert gpu.statistics(d).compilations - before.compilations <= 1


@on_device
def test_index_corrections_for_views_and_broadcasts(d):
    data = np.arange(5*7*11*13, dtype="f4").reshape(5, 7, 11, 13)
    a = gpu.asarray(data, device=d)
    bias = np.arange(6, dtype="f4").reshape(1, 6, 1)
    b = gpu.asarray(bias, device=d)
    first = (slice(None), None, slice(None), slice(1, None, 3), slice(1, None, 2), None)
    other = (slice(None, None, -1), None, slice(None, None, -1),
             slice(10, 0, -3), slice(12, 0, -2), None)
    plan = t.plan(t.lazy(a[first]) + t.lazy(b))
    for key in (first, other):
        ref = data[key] + bias
        np.testing.assert_array_equal(plan(a[key], b).numpy(), ref)
        np.testing.assert_array_equal(t.plan(t.lazy(a[key]).sum(axis=(0, 3, 4)))().numpy(),
                                      data[key].sum(axis=(0, 3, 4)))


@on_device
def test_compact_exceptional_replay(d):
    x = gpu.asarray(np.array([np.inf], "f4"), device=d)
    n = (1 << 21) + 1
    a = x.broadcast_to((n,))
    p = t.plan(t.lazy(a).sum())
    before = gpu.statistics(d)
    result = p()
    after = gpu.statistics(d)
    assert after.replayed - before.replayed == 1
    assert after.read_bytes - before.read_bytes == p.read_bytes + 4
    assert np.isposinf(result.numpy())
    v = gpu.asarray(np.ones(1 << 18, "f4"), device=d)
    dot = t.plan(t.dot(t.lazy(a[:v.shape[0]]), v))
    before = gpu.statistics(d)
    got = dot()
    assert gpu.statistics(d).read_bytes - before.read_bytes == dot.read_bytes + 4 + v.nbytes
    assert np.isposinf(got.numpy())


@on_device
def test_partial_page_boundary(d):
    # One row more than the partials page. An exception in the tail must
    # use the global component number when gathering the original term.
    n = (1 << (18 if d.fp64 else 19)) + 1
    h = np.ones((n, 1), "f4")
    h[0, 0] = np.inf
    a = gpu.asarray(h, device=d)[::-1]
    p = t.plan(t.lazy(a).sum(1))
    assert p.temporary_bytes == (8 << 20) < p.read_bytes
    before = gpu.statistics(d)
    result = p()
    after = gpu.statistics(d)
    assert after.host_reviews - before.host_reviews == 2
    assert after.read_bytes - before.read_bytes == p.read_bytes + 4
    np.testing.assert_equal(result.numpy(), h[::-1, 0])


@on_device
def test_broadcast_matrix_repair_and_strided_destination(d):
    a = gpu.asarray(np.array([np.inf], "f4"), device=d).broadcast_to((2, 257))
    h = np.ones((257, 3), "f4")
    h[:, 1] *= -1
    b = gpu.asarray(h, device=d)[::-1]
    buf = gpu.asarray(np.full((2, 6), -7, "f4"), device=d)
    dst = buf[::-1, 1::2]
    plan = t.plan(t.lazy(a) @ b, out=dst)
    before = gpu.statistics(d)
    assert plan() is dst
    after = gpu.statistics(d)
    assert after.replayed > before.replayed
    np.testing.assert_equal(dst.numpy(), np.array([[np.inf, -np.inf, np.inf]] * 2))
    np.testing.assert_equal(buf.numpy()[:, ::2], -7)


@on_backend
def test_mixed_precision_graph_rounding_and_rebind(d):
    # The sign of a surviving subnormal and the half-ULP decision both
    # depend on keeping the original terms in the exact replay.
    for dtype in ("f4", "f8") if d == "cpu" or d.fp64 else ("f4",):
        info = np.finfo(dtype)
        h = np.array([[1, info.eps/2, info.smallest_subnormal],
                      [1, -info.smallest_subnormal, -1]], dtype)
        v = np.ones(3, dtype)
        x, y = array(h, d), array(v, d)
        m = t.lazy(x)
        plan = t.plan((m.sum(1), t.matvec(m, y)))
        for args in ((x, y), (x[:, ::-1], y[::-1])):
            for result in plan(*args):
                np.testing.assert_equal(host(result), np.array([1+info.eps, -info.smallest_subnormal], dtype))


def test_borrowed_input_metadata_revalidated():
    a = np.arange(6, dtype="f4")
    p = t.plan(t.lazy(a).sum())
    a.resize((2, 3), refcheck=False)
    with pytest.raises(core.ShapeError):
        p()


@on_backend
def test_shared_leaf_promotions_keep_one_binding(d):
    if d != "cpu" and not d.fp64:
        pytest.skip("needs FP64")
    h = np.arange(16, dtype="f4")
    a = array(h, d)
    scalar = np.float64(.25)
    for x in (h, a):
        v = t.lazy(x)
        p = t.plan((v + v, v + scalar), device=d)
        assert len(p.inputs) == 2 and p.inputs[0] is x
        assert p.operations == ("add", "cast", "add")
        assert p.types[:2] == (h.dtype, scalar.dtype)
        for data in (h[::-1], a[::-1]):
            first, second = p(data, scalar)
            np.testing.assert_equal(host(first), 2*h[::-1])
            np.testing.assert_equal(host(second), h[::-1].astype("f8") + scalar)

    # Nonzero NumPy mask bytes all represent one when promoted.
    raw = np.array([0, 2, 255], "u1").view("?")
    value = t.plan(t.lazy(raw) + scalar, device=d)()
    np.testing.assert_equal(host(value), [.25, 1.25, 1.25])


@on_backend
def test_matvec_complex_across_entry_points(d):
    h = np.array([[1+2j,3-1j,-2j],[.5,2j,3+4j]],"c8")
    x = np.array([1j,1-2j,2],"c8")
    matrix, vector = array(h,d), array(x,d)
    if d != "cpu":
        assert gpu.supports("tensor.matvec", "c8", device=d)
        assert gpu.supports("complex.matvec", "c8", device=d)
        assert gpu.explain("mean", "c8",device=d).review == "finalize"
    for fn in (t.matvec,cx.matvec):
        dst = array(np.empty(2,"c8"),d)
        assert fn(matrix,vector,out=dst) is dst
        np.testing.assert_equal(host(dst),h@x)
        np.testing.assert_equal(host(fn(t.lazy(matrix[:,::-1]),
                                        vector[::-1]).eval()),h@x)
    product = t.lazy(matrix) @ vector
    np.testing.assert_equal(host(product.eval()),h@x)
    np.testing.assert_equal(host((t.lazy(vector) @ vector).eval()),x@x)


@on_device
def test_vdot_plan_uses_public_namespace(d):
    h = np.arange(16, dtype="f4").reshape(4, 4)
    x = gpu.asarray(h, device=d)
    before = gpu.statistics(d)
    direct = gpu.plan("tensor.vdot", x, x)
    graph = t.plan(t.vdot(t.lazy(x), x))
    promoted = gpu.plan("complex.vdot", x, x)
    assert promoted == gpu.plan("vdot", x, x)
    assert direct.read_bytes == graph.read_bytes == promoted.read_bytes // 2
    assert direct.route == graph.blocks[0].route == gpu.explain("tensor.vdot", "f4", device=d).route
    assert promoted.route == gpu.explain("complex.vdot", "f4", device=d).route
    assert gpu.statistics(d) == before
    result = graph()
    assert gpu.statistics(d).read_bytes - before.read_bytes == direct.read_bytes
    assert result.dtype == h.dtype
    np.testing.assert_equal(result.numpy(), np.vdot(h, h))
