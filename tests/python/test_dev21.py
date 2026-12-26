"""Typed plan, register lifetime, native product layout and precision replay."""
import numpy as np
import pytest

from radix import arithmetic as ar, complex as cx, core, elementary as el, gpu, linalg, tensor as t

devices = gpu.devices()
on_device = pytest.mark.parametrize("d", devices, ids=lambda d: getattr(d, "backend", None))
on_backend = pytest.mark.parametrize("d", ["cpu", *devices], ids=lambda d: getattr(d, "backend", "cpu"))


def array(a, d):
    return a if d == "cpu" else gpu.asarray(a, device=d)


def host(a):
    return a.numpy() if isinstance(a, gpu.Array) else a


def test_planning_validates_host_aliases():
    a = np.arange(12, dtype="f4")
    x = t.lazy(a[:-1])
    for call in (t.plan, t.evaluate):
        with pytest.raises(core.ShapeError, match="overlapping"):
            call(-x, device="cpu", out=a[1:])
    t.plan(-x, device="cpu", out=a[:-1])
    np.testing.assert_equal(a, np.arange(12, dtype="f4"))


@on_backend
def test_bare_array_and_expressions_share_one_graph(d):
    h = np.arange(16, dtype="f4")
    a = array(h, d)
    x = t.lazy(a) + a
    roots = (a, x, x*x)
    if d != "cpu":
        before = gpu.statistics(d)
    info = t.plan(roots)
    assert info.operations == ("add", "multiply") and len(info.blocks) == 1
    values = t.evaluate(roots)
    if d != "cpu":
        after = gpu.statistics(d)
        assert after.launches-before.launches == 2  # one block and one input copy
        assert after.copies-before.copies == 1
    for v, expected in zip(values, (h, 2*h, 4*h*h)):
        np.testing.assert_equal(host(v), expected)


@on_device
def test_planning_uses_bound_output_layout(d):
    h = np.arange(16, dtype="f4")
    a = gpu.asarray(h, device=d)
    x = t.lazy(a) + a
    dst = gpu.empty((32,), dtype="f4", device=d)[::2]
    # Only the last target of a repeated output is bound to the kernel.
    plan = t.plan((x, x), out=(dst, None))
    assert plan.blocks[0].route == gpu.explain("add", device=d).route
    values = t.evaluate((x, x), out=(dst, None))
    for v in values:
        np.testing.assert_equal(v.numpy(), h+h)
    if d.fp64:
        y = t.lazy(a).astype("f8")
        dst = gpu.empty((32,), dtype="f8", device=d)[::2]
        assert t.plan((y, y), out=(dst, None)).temporary_bytes == 0
        assert t.plan((y, y), out=(None, dst)).temporary_bytes == dst.nbytes
        plan = t.plan((y, y+y), out=(dst, None))
        assert len(plan.blocks) == 2
        assert plan.blocks[1].route == gpu.explain("add", "f8", device=d, layout="strided").route
        before = gpu.statistics(d)
        _, total = t.evaluate((y, y+y), out=(dst, None))
        assert gpu.statistics(d).static_launches == before.static_launches
        np.testing.assert_equal(total.numpy(), h+h)


@on_device
def test_vdot_plan_accounts_for_complex_promotion(d):
    a = gpu.asarray(np.arange(16, dtype="f4"), device=d)
    dst = gpu.empty((), dtype="c8", device=d)
    before = gpu.statistics(d)
    plan = gpu.plan("vdot", a, a, out=dst)
    dot = gpu.plan("dot", a, a)
    assert plan.staged and not dot.staged
    assert plan.read_bytes == 2*dot.read_bytes
    # One shared input, one promotion, one live conversion buffer.
    assert plan.temporary_bytes == plan.read_bytes + a.size*dst.dtype.itemsize
    separate = gpu.plan("vdot", a, a[:], out=dst)
    assert separate.temporary_bytes == separate.read_bytes + 2*a.size*dst.dtype.itemsize
    assert plan.route == gpu.explain("vdot", device=d).route != "cuda_static"
    with pytest.raises(TypeError, match="dtype"):
        gpu.plan("vdot", a, a, out=a[0])
    with pytest.raises(TypeError, match="dtype"):
        cx.vdot(a, a, out=a[0])
    assert gpu.statistics(d) == before
    assert cx.vdot(a, a, out=dst) is dst
    after = gpu.statistics(d)
    assert after.read_bytes-before.read_bytes == plan.read_bytes
    assert after.static_launches == before.static_launches
    assert dst.numpy()[()] == 1240+0j


@on_backend
def test_typed_round_trip(d):
    h = np.array([-0., 3., -.125, 5., -2., np.inf], "f4")
    x = t.lazy(array(h, d))
    valid = ar.isfinite(x)
    m, e = el.frexp(t.where(valid, x, np.float32(-1)))
    roots = (m, e, valid, el.ldexp(m, e), ~valid)
    desc = t.plan(roots)
    assert desc.operations.count("isfinite") == 1
    assert tuple(desc.types[i] for i in desc.outputs) == tuple(map(np.dtype, ("f4","i4","?","f4","?")))
    mantissa, exponent, mask, result, inverse = map(host, t.evaluate(roots))
    ref = np.where(np.isfinite(h), h, np.float32(-1))
    np.testing.assert_equal(mantissa, np.frexp(ref)[0])
    np.testing.assert_equal(exponent, np.frexp(ref)[1])
    np.testing.assert_equal(mask, np.isfinite(h))
    np.testing.assert_equal(inverse, ~np.isfinite(h))
    np.testing.assert_equal(result.view("u4"), ref.view("u4"))


@on_backend
def test_large_graph_and_repeated_outputs(d):
    h = np.arange(7, dtype="f4")
    a = array(h.copy(), d)
    x = t.lazy(a)
    # One expression exceeds the former recursion and instruction limits.
    y = x
    for _ in range(1031):
        y = -y
    info = t.plan(y)
    assert len(info.blocks) >= 5
    assert info.peak_intermediates <= 2
    assert all(b.end - b.begin <= info.instruction_limit for b in info.blocks)
    np.testing.assert_equal(host(y.eval()), -h)
    # Force a cut on the buffer count and keep the original input alive.
    roots = tuple(x + np.float32(i) for i in range(1, 67))
    outputs = (a,) + (None,)*(len(roots)-1)
    info = t.plan(roots, out=outputs)
    assert len(info.blocks) > 1
    assert all(len(b.inputs)+len(b.outputs) <= info.buffer_limit for b in info.blocks)
    if d != "cpu":
        assert info.staged_outputs == (0,)
    values = t.evaluate(roots, out=outputs)
    assert values[0] is a
    for i, value in enumerate(values):
        np.testing.assert_equal(host(value), h+i+1)
    same = t.evaluate((y,)*65)
    assert len(same) == 65
    np.testing.assert_equal(host(same[-1]), -(h+1))


@on_backend
def test_mixed_blocks_and_lifetime(d):
    if d != "cpu" and not d.fp64:
        pytest.skip("FP64 unavailable")
    h = np.linspace(.75, 1.25, 31, dtype="f4")[::-1]
    a = array(h, d)
    x = t.lazy(a)
    z = (x + x)*x + x
    expr = (z + np.float64(.25))*np.float64(.5)
    if d != "cpu":
        before = gpu.statistics(d)
    desc = t.plan(expr)
    if d != "cpu":
        assert before == gpu.statistics(d)
        assert len(desc.blocks)==3
        assert desc.peak_intermediates == 2 and desc.temporary_bytes == h.size*12
        assert len(desc.blocks[1].release)==1 and len(desc.blocks[2].release)==1
    result = expr.eval()
    if d != "cpu":
        after = gpu.statistics(d)
        assert after.launches-before.launches==3 and after.copies==before.copies
        assert after.read_bytes==before.read_bytes
    expected = (((h+h)*h+h).astype("f8")+.25)*.5
    np.testing.assert_equal(host(result), expected)
    both = t.evaluate((z,expr))
    np.testing.assert_equal(host(both[0]),(h+h)*h+h)
    np.testing.assert_equal(host(both[1]),expected)


@on_device
def test_interleaved_views_and_layout_query(d):
    h = np.arange(24, dtype="f4").reshape(6,4)
    a = gpu.asarray(h, device=d)
    x = t.lazy(a[:,0])
    t.evaluate((-x, x+x), out=(a[:,0], a[:,1]))
    np.testing.assert_equal(a[:,0].numpy(), -h[:,0])
    np.testing.assert_equal(a[:,1].numpy(), 2*h[:,0])
    flat = gpu.explain("add", device=d)
    stride = gpu.explain("add", layout="strided", device=d)
    assert stride.supported and stride.packing=="none"
    assert flat.buffer_limit == (31 if d.backend=="metal" else 64)
    assert stride.route != "cuda_static"
    if gpu.statistics(d).cuda_static:
        assert flat.route == "cuda_static" and stride.route == "nvrtc"
    assert gpu.explain("sum",device=d).readback=="partials"
    assert gpu.explain("matmul",device=d,layout="strided").readback=="counter"


@on_device
def test_large_broadcast_reduction(d):
    # 257 partial groups and a non-power-of-two tail. Both the reduction
    # and the exceptional replay must address the single underlying value.
    n = (1 << 21) + 1
    data = gpu.asarray(np.array([1., np.inf], dtype="f4"), device=d)
    for i, expected in enumerate((n, np.inf)):
        x = data[i:i+1].broadcast_to((n,))
        assert gpu.plan("sum", x).groups == 257
        assert x.sum() == expected


@on_device
def test_only_retry_logical_row(d):
    data = np.ones(1<<20,"f4")
    data[33] = np.inf
    a = gpu.asarray(data, device=d)
    x = a[32:64].reshape((4,8))[::-1,::-1]
    before = gpu.statistics(d)
    np.testing.assert_equal(x.sum(axis=1),[8.,8.,8.,np.inf])
    after = gpu.statistics(d)
    assert after.replayed - before.replayed == 1
    assert after.read_bytes-before.read_bytes == (128 if d.fp64 else 64) + 32


@on_device
def test_native_strided_products(d):
    h = np.arange(35*40, dtype="f4").reshape(35,40)%7
    a = gpu.asarray(h, device=d)
    buf = gpu.full((72,72),-1,"f4",device=d)
    target = buf[70:0:-2,1:71:2].T
    left, right = a[:,::-1], a[:,::-1].T
    before = gpu.statistics(d)
    assert t.matmul(left,right,out=target) is target
    dot = linalg.dot(a[0,::-1],a[1,:])
    assert linalg.matvec(a, a[0,::-1],out=buf[0,1:71:2]).shape==(35,)
    after = gpu.statistics(d)
    assert after.copies == before.copies
    assert dot == h[0,::-1]@h[1,:]
    np.testing.assert_equal(target.numpy(), h@h.T)
    np.testing.assert_equal(buf[0,1:71:2].numpy(), h@h[0,::-1])
    assert buf.numpy()[1,1]==-1
    # Aliased destination must be staged, including across the review pass.
    h = h[:5,:5]
    a = gpu.asarray(h,device=d)
    assert t.matmul(a,a.T,out=a) is a
    np.testing.assert_equal(a.numpy(), h@h.T)


@on_device
def test_complex_strided_replay(d):
    h = (np.arange(48,dtype="f4").reshape(6,8)%5).astype("c8")
    h.imag = h.real-2
    a = gpu.asarray(h, device=d)
    x,y = a[::-1,::2].T,a[:,1::2]
    np.testing.assert_equal(cx.vdot(x,y), np.vdot(h[::-1,::2].T,h[:,1::2]))
    out = gpu.zeros((8,8),"c8",device=d)
    t.matmul(x,y,out=out[::2,1::2])
    np.testing.assert_equal(out[::2,1::2].numpy(), h[::-1,::2].T@h[:,1::2])
    # Non-finite terms make the host repair use logical indices.
    b = np.arange(36, dtype="f4").reshape(6,6)+1
    b[0,1] = np.inf
    src = gpu.asarray(b,device=d)
    dest = gpu.zeros((6,6),"f4",device=d)
    t.matmul(src[::2,1::2],src[1::2,::2],out=dest[::2,::-2])
    expected = np.array([[sum(float(x)*float(y) for x,y in zip(row,col)) for col in b[1::2,::2].T]
                         for row in b[::2,1::2]],"f4")
    np.testing.assert_equal(dest[::2,::-2].numpy(),expected)


@on_backend
def test_explicit_integer_conversion_is_not_scale_saturation(d):
    x = np.array([2**40+3,-2**40-4], "i8")
    cast = t.lazy(x).astype("i4", casting="unsafe")
    np.testing.assert_equal(cast.eval(device=d), [3,-4])
    r = el.ldexp(np.array([1.,-1.],"f4"), x, device=d)
    assert np.isposinf(r[0]) and r[1]==0 and np.signbit(r[1])


@on_device
def test_resident_work_plans(d):
    x = gpu.asarray(np.arange(36,dtype="f4").reshape(6,6),device=d)
    b = gpu.empty((6,6),dtype="f4",device=d)
    before = gpu.statistics(d)
    dot = gpu.plan("dot",x[0],x[1,::-1])
    normal = gpu.plan("matmul",x,x.T,out=b.T)
    staged = gpu.plan("matmul",x,x.T,out=x)
    sums = gpu.plan("sum",x[::-1],axis=0)
    vector = gpu.plan("matvec",x,x[0])
    assert gpu.statistics(d) == before
    assert dot.route!="cuda_static" and dot.shape==()
    assert normal.shape==(6,6) and normal.algorithm=="tiled" and not normal.staged
    assert vector.shape==(6,) and vector.algorithm=="row"
    assert staged.staged and staged.temporary_bytes==normal.temporary_bytes + x.nbytes
    assert sums.shape==(6,) and sums.read_bytes==6*dot.read_bytes
    before = gpu.statistics(d)
    linalg.dot(x[0],x[1,::-1])
    t.matmul(x,x.T,out=b.T)
    x[::-1].sum(axis=0)
    after = gpu.statistics(d)
    assert after.read_bytes-before.read_bytes == dot.read_bytes+normal.read_bytes+sums.read_bytes
    with pytest.raises(core.ShapeError):
        gpu.plan("matmul",x,x[:3])
    with pytest.raises(core.ShapeError):
        gpu.plan("dot",x,x.T)


@on_device
def test_dense_replay_gathers_only_affected_components(d):
    a = np.full((92,9),1.+2.j,"c8")
    a[:,2] = complex(1.,np.inf)
    x = gpu.asarray(a,device=d)[::-1,::-1]
    plan = gpu.plan("sum",x,axis=1)
    before = gpu.statistics(d)
    result = x.sum(axis=1)
    after = gpu.statistics(d)
    np.testing.assert_equal(result.real,9.)
    assert np.isposinf(result.imag).all()
    assert after.replayed-before.replayed==len(a)
    assert after.read_bytes-before.read_bytes==plan.read_bytes+a.size*4
    assert after.launches-before.launches==2


@on_device
def test_wide_copy_preserves_storage_bits(d):
    if not d.fp64:
        pytest.skip("FP64 unavailable")
    a = np.arange(80, dtype="f8").reshape(8,10)
    a[0,:3] = [-0.,np.finfo("f8").smallest_subnormal,np.nan]
    for h in (a,a.astype("c16")):
        if h.dtype.kind=="c":
            h.imag = a[::-1]
        actual = gpu.asarray(h,device=d)[::-2,::-1].T.copy().numpy()
        assert actual.tobytes() == h[::-2,::-1].T.tobytes()
        actual = gpu.asarray(h,device=d)[::2,::-1].T.copy().numpy()
        assert actual.tobytes() == h[::2,::-1].T.tobytes()
