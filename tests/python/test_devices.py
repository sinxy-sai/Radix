import subprocess
import sys

import numpy as np
import pytest

from radix import arithmetic, complex as cx, core, elementary as el, gpu, linalg, tensor


devices = gpu.devices()
on_device = pytest.mark.parametrize("d", devices, ids=lambda d: getattr(d, "backend", None))


def name(d):
    index = sum(item.backend == d.backend for item in devices[:d.index])
    return f"{d.backend}:{index}"


def test_tensor_facade():
    assert "sum" in tensor.__all__ and not hasattr(core, "sum")
    x = np.arange(12., dtype="f4").reshape(3,4)
    out = np.empty((3,6), dtype="f4")[:,::2]
    assert tensor.matmul(x,x.T,out=out) is out
    np.testing.assert_array_equal(out,x@x.T)
    for key in ("metal:-1", "bad:0", "gpu:", "hip:abc", "cuda:9999"):
        with pytest.raises(ValueError):
            gpu.asarray(x,device=key)


@on_device
def test_select_and_fuse(d):
    key = name(d)
    x = np.arange(1,18,dtype="f4")
    with core.execution(device=key):
        a = gpu.asarray(x)
        assert a.device == d.index == gpu.asarray(x,device=d).device
        np.testing.assert_array_equal(arithmetic.add(a,a).numpy(), x+x)
        np.testing.assert_allclose(el.sin(a).numpy(), np.sin(x), atol=2e-6)
        np.testing.assert_allclose(el.sin(x,device=key), np.sin(x), atol=2e-6)
        out = np.empty((17,2),dtype="f4")[:,1]
        assert tensor.evaluate(np.sqrt(a+a),out=out) is out
        np.testing.assert_allclose(out,np.sqrt(x+x),rtol=2e-6)
        if not d.fp64:
            with pytest.raises(ValueError):
                gpu.asarray(x.astype("f8"))


@on_device
@pytest.mark.parametrize("dtype", [np.float32,np.float64])
def test_elementary(d,dtype):
    if dtype is np.float64 and not d.fp64:
        pytest.skip("no native FP64")
    x = np.linspace(.01,.92,139,dtype=dtype)
    a = gpu.asarray(x,device=d)
    for val, ref in ((a,x),(tensor.lazy(x),x)):
        # Exercise all real elementary operations, including binary argument order.
        def graph(t):
            return (np.exp(t) + np.log(t) + np.sqrt(t) + np.sin(t) + np.cos(t)
                    + np.log2(t) + np.log10(t) + np.log1p(t) + np.exp2(t) + np.expm1(t)
                    + np.tan(t) + np.arcsin(t) + np.arccos(t) + np.arctan(t)
                    + np.arctan2(t, t+t) + np.power(t,t+t))
        result = graph(val).eval()
        if isinstance(result,gpu.Array):
            assert result.device == d.index
            result = result.numpy()
        eps = np.finfo(dtype).eps
        np.testing.assert_allclose(result,graph(ref),rtol=32*eps,atol=64*eps)


@on_device
@pytest.mark.parametrize("dtype", [np.float32,np.float64,np.complex64,np.complex128])
def test_product(d,dtype):
    if np.dtype(dtype).char in "dD" and not d.fp64:
        pytest.skip("no native FP64")
    gen = np.random.default_rng(31)
    def make(shape):
        a = gen.normal(size=shape)
        if np.dtype(dtype).kind == "c":
            a = a + 1j*gen.normal(size=shape)
        return a.astype(dtype)
    x,y = make((11,23))[:,::-1],make((23,15))
    a,b = (gpu.asarray(t,device=d) for t in (x,y))
    result = a@b
    assert result.device == d.index and result.dtype == dtype
    expected = tensor.matmul(x,y,device="cpu")
    np.testing.assert_array_equal(result.numpy(),expected)
    np.testing.assert_array_equal(tensor.matmul(x,y,device=name(d)),expected)
    np.testing.assert_array_equal((a@np.empty((23,0),dtype=dtype)).numpy(),np.empty((11,0),dtype=dtype))
    with pytest.raises(core.ShapeError):
        tensor.matmul(a,a)
    zeros = tensor.matmul(np.empty((2,0),dtype),np.empty((0,4),dtype),device=name(d))
    np.testing.assert_array_equal(zeros,np.zeros((2,4),dtype))
    if np.dtype(dtype).kind != "c":
        top = np.finfo(dtype).max
        tiny = np.finfo(dtype).smallest_subnormal
        u = np.array([[top,1,-top],[tiny,tiny,0],[np.inf,2,-np.inf],[top,top,0]],dtype)
        v = np.array([[2,1,.5],[1,1,.5],[2,1,.5]],dtype)
        np.testing.assert_array_equal(linalg.matmul(u,v,device=name(d)),linalg.matmul(u,v))
    else:
        np.testing.assert_array_equal(cx.matmul(a,b).numpy(), expected)


@on_device
@pytest.mark.parametrize("dtype", [np.complex64,np.complex128])
def test_complex(d,dtype):
    if dtype is np.complex128 and not d.fp64:
        pytest.skip("no native FP64")
    gen = np.random.default_rng(19)
    x = (gen.normal(size=(5,17)) + 1j*gen.normal(size=(5,17))).astype(dtype)
    a = gpu.asarray(x,device=d)
    np.testing.assert_array_equal(cx.conj(a).numpy(), x.conj())
    tol = 8*np.finfo(dtype).eps
    np.testing.assert_allclose(cx.abs(a).numpy(), np.abs(x), rtol=tol)
    np.testing.assert_allclose(cx.angle(a).numpy(), np.angle(x), atol=tol)
    np.testing.assert_array_equal(cx.dot(a.reshape((85,)),a.reshape((85,))),cx.dot(x.ravel(),x.ravel()))
    np.testing.assert_array_equal(cx.vdot(a,a),cx.vdot(x,x))
    with pytest.raises(core.ShapeError):
        a.reshape((1,))
    def graph(z):
        return np.exp(z)+np.sqrt(z)-np.log(z)+np.cos(z)+np.sin(z)+np.conj(z)*z/z
    tol = 48*np.finfo(dtype).eps
    np.testing.assert_allclose(graph(a).eval().numpy(),graph(x),rtol=tol,atol=tol)
    if d.fp64:
        np.testing.assert_array_equal(a.sum(axis=1),tensor.sum(x,1))
        np.testing.assert_array_equal(a.sum(axis=0),tensor.sum(x,0))
        np.testing.assert_array_equal(a.sum(),tensor.sum(x))


@on_device
def test_promotion_and_scope(d):
    x = np.array([1, 16777216, 3], dtype="f4")
    with core.execution(device=name(d)):
        a = gpu.asarray(x)
        expected = x.sum(dtype="f8").astype("f4")
        np.testing.assert_equal(a.sum(), expected)
        np.testing.assert_allclose(el.exp(x[:1]), np.exp(x[:1]), rtol=1.e-6)
        c = gpu.asarray(a, dtype="c8")
        np.testing.assert_array_equal(c.numpy(), x.astype("c8"))
        np.testing.assert_array_equal((a+c).eval().numpy(), x+x.astype("c8"))
        m = gpu.asarray(x.reshape(1,3))
        ref = tensor.matmul((x+x).reshape(1,3),x.reshape(3,1),device="cpu")
        np.testing.assert_array_equal(((m+m) @ x.reshape(3,1)).numpy(), ref)
        np.testing.assert_array_equal(linalg.matvec(m,a).numpy(),ref[0]*np.float32(.5))
        np.testing.assert_equal(linalg.dot(a,a),ref[0,0]*np.float32(.5))
        with pytest.raises(ValueError):
            gpu.asarray(c, dtype="f4")
        if d.fp64:
            wide = gpu.asarray(np.array([.25], dtype="f8"))
            ans = ((a+np.float32(1))+wide).eval()
            np.testing.assert_array_equal(ans.numpy(), (x+np.float32(1)).astype("f8")+.25)
            np.testing.assert_array_equal((a+wide).eval().numpy(), x.astype("f8")+.25)
        elif d.backend == "metal":
            with pytest.raises(ValueError):
                el.exp(x.astype("f8"))
    lazy = el.sin(tensor.lazy(x))
    assert isinstance(lazy,tensor.Expression)


@pytest.mark.skipif(sys.platform != "win32" or not devices, reason="Windows GPU shutdown")
def test_release_pool_before_dll_teardown():
    # Run our check after the extension's exit hook. The interpreter may
    # still own arrays then, so returning the last block must not refill a pool.
    script = """
import atexit

@atexit.register
def check():
    live.clear()
    if all(gpu.pool_info(d)[:2] == (0, 0) for d in devices):
        print("pools drained")

from radix import gpu
devices = gpu.devices()
assert devices
live = []
for d in devices:
    gpu.set_cache_limit(1 << 20, d)
    live.append(gpu.empty(1024, 'f4', device=d))
    gpu.empty(1024, 'f4', device=d)
    assert gpu.pool_info(d).cached_bytes == 4096
"""
    flags = ["-S"] if sys.flags.no_site else []
    child = subprocess.run([sys.executable, *flags, "-c", script], check=True, stdout=subprocess.PIPE, timeout=120)
    assert b"pools drained" in child.stdout


@on_device
def test_pool_last_owner_and_limit(d):
    from concurrent.futures import ThreadPoolExecutor

    original = gpu.pool_info(d).limit_bytes
    data = np.arange(2048, dtype="f4")
    gpu.clear_cache(d)
    try:
        gpu.set_cache_limit(data.nbytes, d)
        before = gpu.pool_info(d)
        a = gpu.asarray(data, device=d)
        view = a.reshape((32, 64))
        del a
        assert gpu.pool_info(d).cached_bytes == 0
        b = gpu.asarray(-data, device=d)
        np.testing.assert_array_equal(view.numpy().ravel(), data)
        del b
        assert gpu.pool_info(d).cached_bytes == data.nbytes
        a = gpu.asarray(data, device=d)
        assert gpu.pool_info(d).hits == before.hits + 1
        owners = [a]
        del a
        with ThreadPoolExecutor(1) as pool:
            pool.submit(owners.clear).result()
        assert gpu.pool_info(d).cached_bytes == data.nbytes
        gpu.clear_cache(d)
        np.testing.assert_array_equal(view.numpy().ravel(), data)
        gpu.set_cache_limit(0, d)
        del view
        assert gpu.pool_info(d).cached_bytes == 0
        with pytest.raises(ValueError):
            gpu.set_cache_limit(-1, d)
    finally:
        gpu.set_cache_limit(original, d)


@on_device
def test_fp32_small_arguments(d):
    info = np.finfo(np.float32)
    tiny = info.smallest_subnormal
    x = np.array([0., -0., 2.**-30, -2.**-30, .125, -.125, .5, -.5, .75], "f4")
    a = gpu.asarray(x, device=d)
    for op in (np.log1p, np.expm1):
        actual = op(a).eval().numpy()
        np.testing.assert_array_equal(actual[:4].view("u4"), x[:4].view("u4"))
        np.testing.assert_allclose(actual, op(x.astype("f8")), rtol=4*info.eps, atol=0)
    z = np.array([3.e-30+4.e-30j, 3.e30+4.e30j, 0j], "c8")
    np.testing.assert_allclose(cx.abs(gpu.asarray(z, device=d)).numpy(),
                               [5.e-30, 5.e30, 0.], rtol=4*info.eps, atol=0)
    # Check both ties to zero and ties to an even nonzero significand.
    v = np.array([tiny, -tiny, 3*tiny, info.tiny, info.tiny, -info.tiny, tiny], "f4")
    w = np.array([.5, .5, .5, .5, -tiny, tiny, info.max], "f4")
    u, b = (gpu.asarray(t, device=d) for t in (v,w))
    with np.errstate(under="ignore"):
        for op in (np.multiply, np.add, np.subtract):
            np.testing.assert_array_equal(op(u,b).eval().numpy().view("u4"), op(v,w).view("u4"))
    t = np.array([tiny, tiny, -tiny], "f4")
    np.testing.assert_equal(gpu.asarray(t, device=d).sum(), tiny)
    np.testing.assert_equal(linalg.dot(t, np.ones_like(t), device=name(d)), tiny)


@on_device
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_product_rounding_and_replay(d, dtype):
    if dtype is np.float64 and not d.fp64:
        pytest.skip("no native FP64")
    # Non-multiple tiles, half-ULP ties and an extra term smaller than any
    # product residual the destination format can store.
    info = np.finfo(dtype)
    tiny = info.smallest_subnormal
    a = np.zeros((19, 65), dtype)
    b = np.zeros((65, 35), dtype)
    a[:, :3] = [1, info.eps/2, tiny]
    b[:2] = 1
    b[2, ::2] = tiny
    expected = np.ones((19, 35), dtype)
    expected[:, ::2] = np.nextafter(dtype(1), dtype(2))
    np.testing.assert_array_equal(linalg.matmul(a, b, device=name(d)), expected)
    # Only one cell overflows during accumulation. Gather and scatter must
    # touch the corresponding row and column, including at the tile edge.
    a.fill(0)
    b.fill(0)
    a[-1, [0, 1, -1]] = [info.max, 5, -info.max]
    b[[0, 1, -1], -1] = [2, 1, 2]
    expected.fill(0)
    expected[-1, -1] = 5
    np.testing.assert_array_equal(linalg.matmul(a, b, device=name(d)), expected)


@on_device
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_parallel_dot(d, dtype):
    if np.dtype(dtype).char in "dD" and not d.fp64:
        pytest.skip("no native FP64")
    complex_input = np.dtype(dtype).kind == "c"
    n = 16387
    x = np.zeros(n, dtype)
    y = np.ones(n, dtype)
    # Three different groups, including the last lane of a partial block.
    x[[0, 1025, -1]] = [np.finfo(dtype).max, 3+2j if complex_input else 3, -np.finfo(dtype).max]
    y[[0, -1]] = 2
    op = cx.dot if complex_input else linalg.dot
    a, b = gpu.asarray(x, device=d), gpu.asarray(y, device=d)
    np.testing.assert_equal(op(a, b), x[1025])
    np.testing.assert_equal((a.reshape((1,n)) @ b.reshape((n,1))).numpy()[0,0], x[1025])
    if complex_input:
        np.testing.assert_equal(cx.vdot(a,b), x[1025].conjugate())
    np.testing.assert_equal(op(x[:0], y[:0], device=name(d)), 0)
    with pytest.raises(core.ShapeError):
        op(a, y[:-1])
