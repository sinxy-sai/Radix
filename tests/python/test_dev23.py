"""Physical bindings, scheduled instruction order, result placement and shared replay."""
import numpy as np
import pytest

from radix import complex as cx, core, gpu, linalg, tensor as t

devices = gpu.devices()
on_device = pytest.mark.parametrize("d", devices, ids=lambda d: getattr(d, "backend", None))
on_backend = pytest.mark.parametrize("d", ["cpu", *devices], ids=lambda d: getattr(d, "backend", "cpu"))


def array(x, d):
    return x if d == "cpu" else gpu.asarray(x, device=d)


def host(x):
    return x.numpy() if isinstance(x, gpu.Array) else x


@on_backend
def test_compact_widen_and_rebind(d):
    if d != "cpu" and not d.fp64:
        pytest.skip("needs FP64")
    shape = (1024, 1024)
    h = np.array([3.], "f4")
    a = array(h, d)
    x = np.broadcast_to(a, shape) if d == "cpu" else a.broadcast_to(shape)
    b = array(np.array([2.], "f8"), d)
    p = t.plan(t.lazy(x) + b)
    assert p.shapes[0] == p.output_shapes[0] == shape
    assert p.storage_shapes[0] == (1, 1)
    if d != "cpu":
        assert p.temporary_bytes == p.resources.intermediate_bytes == 8
        assert p.blocks[0].storage_shape == (1, 1)
    np.testing.assert_equal(host(p()), 5)
    dense = np.arange(np.prod(shape), dtype="f4").reshape(shape)
    q = p.bind(array(dense, d)[:, ::-1], b)
    assert q.storage_shapes[0] == shape
    if d != "cpu":
        assert q.temporary_bytes == 8 << 20
    np.testing.assert_equal(host(q()), dense[:, ::-1]+2)
    np.testing.assert_equal(host(p()), 5)


@on_device
def test_compact_upload_and_host_finish(d):
    shape = (1 << 20,)
    a = np.broadcast_to(np.array([1.], "f4"), shape)
    before = gpu.statistics(d)
    p = t.plan(t.lazy(a).sum(), device=d)
    assert gpu.statistics(d) == before
    assert p.resources.upload_bytes == 4
    assert p.resources.download_bytes == p.resources.writeback_bytes == 0
    assert p.output_locations == ("host",)
    assert p() == a.size
    after = gpu.statistics(d)
    assert after.read_bytes-before.read_bytes == p.read_bytes
    assert 4 <= after.written_bytes-before.written_bytes < 1024
    x = gpu.asarray(a, device=d)
    assert x.strides == (0,) and not x.writeable
    assert gpu.statistics(d).written_bytes-after.written_bytes == 4
    assert p.bind(x).resources.upload_bytes == 0


@on_device
def test_host_results_and_device_consumers(d):
    a = gpu.asarray(np.ones((4096, 1), "f4"), device=d)
    x = t.lazy(a)
    s = x.sum(1)
    dst = np.empty((4096, 2), "f4")[:, 1]
    p = t.plan(s, out=dst)
    assert p.output_locations == ("host",)
    before = gpu.statistics(d)
    assert p() is dst
    after = gpu.statistics(d)
    assert after.read_bytes - before.read_bytes == p.read_bytes
    assert after.written_bytes - before.written_bytes < dst.nbytes
    np.testing.assert_equal(dst, 1)
    # Duplicated roots own independent outputs, including strided host sinks.
    other = np.empty_like(dst)
    q = t.plan((s, s), out=(dst, other))
    assert q.output_locations == ("host", "host")
    q()
    np.testing.assert_equal(other, 1)
    mixed = t.plan((s, s+s), out=(dst, None))
    assert mixed.output_locations == ("host", "device")
    assert mixed.resources.download_bytes == 0
    assert mixed.resources.intermediate_bytes == dst.nbytes
    assert mixed.peak_intermediates == 1
    assert mixed.blocks[-1].release == (mixed.outputs[0],)
    assert mixed.resources.writeback_bytes == dst.nbytes
    start = gpu.statistics(d)
    v, w = mixed()
    assert gpu.statistics(d).read_bytes - start.read_bytes == mixed.read_bytes
    assert v is dst
    both = t.plan((s, s), out=(None, dst))
    assert both.output_locations == ("device", "host")
    assert both.resources.download_bytes == 0
    a1, a2 = both()
    np.testing.assert_equal(a1.numpy(), 1)
    assert a2 is dst
    np.testing.assert_equal(w.numpy(), 2)
    dot = t.dot(s, s)
    scalar = np.empty((), "f4")
    r = t.plan(dot, out=scalar)
    assert r.output_locations == ("host",)
    assert r() is scalar and scalar == 4096
    assert r.bind(out=None)().numpy() == 4096


@on_device
def test_replay_shared_rows_lifetime_and_components(d):
    row = gpu.asarray(np.array([np.inf, 1, 1], "f4"), device=d)
    view = row[::-1].broadcast_to((4096, 3))
    p = t.plan(t.lazy(view).sum(1))
    for sign in (1, -1):
        row[0] = np.float32(sign*np.inf)
        before = gpu.statistics(d)
        y = p()
        after = gpu.statistics(d)
        assert after.read_bytes-before.read_bytes == p.read_bytes + 12
        assert after.replayed-before.replayed == 4096
        np.testing.assert_equal(y.numpy(), sign*np.inf)
    c = np.array([[complex(np.inf, -np.inf), complex(2, 4)]], "c8")
    a = gpu.asarray(c, device=d).broadcast_to((117, 2))
    p = t.plan(t.lazy(a).sum(1))
    before = gpu.statistics(d)
    result = p()
    assert gpu.statistics(d).read_bytes-before.read_bytes == p.read_bytes + c.nbytes
    np.testing.assert_equal(result.numpy(), complex(np.inf, -np.inf))


@on_device
def test_replay_shared_matrix_pages(d):
    x = gpu.asarray(np.array([np.inf], "f4"), device=d).broadcast_to((8, 257))
    y = gpu.asarray(np.ones((257, 1), "f4"), device=d).broadcast_to((257, 4))
    p = t.plan(t.lazy(x) @ y)
    before = gpu.statistics(d)
    z = p()
    after = gpu.statistics(d)
    assert after.replayed-before.replayed == 32
    assert after.read_bytes-before.read_bytes == p.read_bytes + 32*4 + 4 + 257*4
    assert after.launches-before.launches <= 6
    np.testing.assert_equal(z.numpy(), np.inf)


@on_device
def test_ready_groups_preserve_output_order(d):
    if not d.fp64:
        pytest.skip("needs FP64")
    a = gpu.asarray(np.full(8, 3, "f4"), device=d)
    b = gpu.asarray(np.full(8, -4, "f8"), device=d)
    x, y = t.lazy(a), t.lazy(b)
    p = t.plan((x+x, y+y, x*x, y*y))
    assert [b.instructions for b in p.blocks] == [(0, 2), (1, 3)]
    before = gpu.statistics(d)
    values = p()
    assert gpu.statistics(d).launches - before.launches == 2
    for v, ref in zip(values, (6, -8, 9, 16)):
        np.testing.assert_equal(v.numpy(), ref)
    u, v = x*x, y*y
    z = t.plan((u+u, v+v, (u+u) + v, u.sum(), v.sum()))
    for value, ref in zip(z(), (18, 32, 34, 72, 128)):
        np.testing.assert_equal(value.numpy(), ref)


def test_cpu_products_do_not_pack_repeated_inputs():
    n = 1 << 20
    a = np.broadcast_to(np.array([2.], "f4"), (n,))
    p = t.plan(t.dot(t.lazy(a), a), device="cpu")
    assert p.resources.intermediate_bytes == 0
    core.clear_cache()
    assert p() == 4*n and linalg.dot(a, a, device="cpu") == 4*n
    assert core.cached_bytes() < n
    h = np.arange(24, dtype="f4").reshape(4, 6)[:, ::-2]
    q = t.plan(t.lazy(h.T) @ h)
    part = q()[::2, ::-1]
    assert part.base.ctypes.data % core.alignment == 0
    np.testing.assert_equal(part, (h.T @ h)[::2, ::-1])


@on_backend
def test_strided_products_preserve_rounding_and_complex_order(d):
    f = np.finfo("f4")
    # Both the exact residual at the halfway point and negative underflow matter.
    u = np.array([[1, f.eps/2, f.smallest_subnormal],
                  [-f.smallest_subnormal, 0, 0]], "f4")
    a = array(u[:, ::-1].copy(), d)[:, ::-1]
    b = array(np.array([1], "f4"), d)
    v = np.broadcast_to(b, (3,)) if d == "cpu" else b.broadcast_to((3,))
    expected = np.array([1+f.eps, -f.smallest_subnormal], "f4")
    for y in (t.matvec(a, v), t.plan(t.matvec(t.lazy(a), v))()):
        np.testing.assert_equal(host(y).view("u4"), expected.view("u4"))
    c = (np.arange(12).reshape(3, 4) + 2j).astype("c8")
    left = array(c, d)[:, ::-1]
    right = array(c, d).T
    expected = np.vdot(c[:, ::-1], c.T)
    assert cx.vdot(left, right) == expected
    assert host(t.plan(cx.vdot(t.lazy(left), right))()) == expected


@on_device
def test_broadcast_cast_channels_and_signed_steps(d):
    a = gpu.asarray(np.array([1, -2, 3], "f4"), device=d)[::-1].broadcast_to((15, 3))
    for b in (a.astype("c8"), gpu.asarray(a, dtype="c8")):
        assert b.storage_bytes == 24 and b.nbytes == 360
        assert b.strides == (0, 8)
        np.testing.assert_equal(b.numpy(), np.broadcast_to([3, -2, 1], b.shape))
    x = t.lazy(a).astype("c8")
    p = t.plan(x.sum(0))
    assert p.storage_shapes[p.blocks[0].outputs[0]] == (1, 3)
    np.testing.assert_equal(p().numpy(), [45, -30, 15])


@on_device
def test_collective_decisions_match_eager_and_graph(d):
    a = gpu.asarray(np.arange(12, dtype="f4").reshape(3, 4), device=d)[:, ::-1]
    mask = gpu.asarray(np.array([[True, False], [False, False]]), device=d)
    for name in ("sum", "mean", "prod", "min", "max", "norm", "any", "all"):
        x = mask if name in ("all", "any") else a
        before = gpu.statistics(d)
        info = gpu.plan("tensor."+name, x, axis=1)
        status = gpu.explain("tensor."+name, x.dtype, device=d, layout="strided")
        op = getattr(t, name)
        out = np.empty(info.shape, x.dtype)
        p = t.plan(op(t.lazy(x), axis=1), out=out)
        assert gpu.statistics(d) == before
        assert info.route == p.blocks[-1].route == status.route
        assert info.resources == p.resources
        direct = op(x, axis=1)
        after = gpu.statistics(d)
        assert after.read_bytes-before.read_bytes == info.read_bytes+info.resources.download_bytes
        assert p() is out
        np.testing.assert_equal(out, direct)
    for name in ("tensor.dot", "linalg.dot", "complex.dot", "complex.vdot"):
        x = a[0]
        op = getattr({"tensor": t, "linalg": linalg, "complex": cx}[name.split(".")[0]],
                     name.split(".")[1])
        before = gpu.statistics(d)
        info = gpu.plan(name, x, x)
        assert gpu.statistics(d) == before
        assert op(x, x) == 14
        assert gpu.statistics(d).read_bytes-before.read_bytes == info.read_bytes
    assert not gpu.supports("tensor.min", "c8", device=d)
    with pytest.raises(TypeError):
        gpu.plan("tensor.min", mask.astype("c8", casting="unsafe"))
    if d.fp64:
        other = gpu.asarray(np.ones((4,), "f8"), device=d)
        info = gpu.plan("tensor.dot", x, other)
        assert info.temporary_bytes == info.read_bytes + other.nbytes
        assert t.dot(x, other) == 6


def test_host_alias_lifetime_and_rebind():
    import gc
    x = np.arange(6, dtype="f4").reshape(2, 3)
    plan = t.plan(t.lazy(x) @ x.T, device="cpu")
    got = plan()[:, 1]
    del plan
    gc.collect()
    assert got.flags.writeable
    np.testing.assert_equal(got, [14, 50])
    p = t.plan(t.lazy(x).sum(1), device="cpu")
    other = x.reshape(3, 2).T
    assert other.shape == x.shape and other.strides != x.strides
    np.testing.assert_equal(p.bind(other)(), other.sum(1))
    np.testing.assert_equal(p(), x.sum(1))
