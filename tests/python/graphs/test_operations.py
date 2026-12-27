"""Public contracts at graph, precision and device boundaries."""
import numpy as np
import pytest

from radix import arithmetic as ar, complex as cx, core, elementary as el, gpu, linalg, tensor as t


def test_product_precision():
    x, y = (np.array([1 + s * 2**-23], "f4") for s in (-1, 1))
    z = np.array([-1.], "f8")
    for a in [ar.multiply_add(x, y, z), ar.multiply_add(x, y, z, device="cpu"),
              ar.multiply_add(t.lazy(x), y, z).eval(), t.fuse(ar.multiply_add)(x, y, z)]:
        assert a.dtype == np.float64 and a[0] == -2**-46
    assert (t.lazy(x)*y + z).eval()[0] == 0


@pytest.mark.parametrize("real,comp", [("f4", "c8"), ("f8", "c16")])
def test_complex_promotion(real, comp):
    x = np.array([-1.], real)
    for fn in (cx.sqrt, cx.log, cx.conj, cx.exp):
        for y in (fn(t.lazy(x)).eval(), t.fuse(fn)(x), fn(t.lazy(x) * x * x).eval()):
            assert y.dtype == np.dtype(comp)
            np.testing.assert_array_equal(y, fn(x))
    assert cx.sqrt(t.lazy(x)).eval()[0] == 1j
    axis = np.array([complex(v, s) for v in (-4., -0., 0., 4., -np.inf, np.inf)
                     for s in (0., -0.)], comp)
    expected = np.sqrt(axis).view(real)
    for value in (cx.sqrt(axis), cx.sqrt(t.lazy(axis)).eval(), t.fuse(cx.sqrt)(axis)):
        np.testing.assert_array_equal(value.view(real), expected)
        np.testing.assert_array_equal(np.signbit(value.view(real)), np.signbit(expected))


@pytest.mark.parametrize("real,comp", [("f4", "c8"), ("f8", "c16")])
def test_complex_exceptional(real, comp):
    m = float(np.finfo(real).max)
    a = np.array([complex(m, m), complex(m, -m)], comp)
    b = np.array([1+1j, 1-1j], comp)
    np.testing.assert_array_equal(cx.divide(a, b), [m, m])
    z = np.array([complex(np.inf, 0.), complex(-np.inf, -0.), complex(1., np.inf),
                  complex(-1., 0.), complex(-1., -0.)], comp)
    for d in gpu.devices():
        if real == "f8" and not d.fp64:
            continue
        np.testing.assert_array_equal(cx.divide(gpu.asarray(a,device=d), b).numpy(), [m, m])
        w = cx.sqrt(gpu.asarray(z, device=d)).numpy()
        np.testing.assert_array_equal(w, np.sqrt(z))
        np.testing.assert_array_equal(np.signbit(w.imag), np.signbit(np.sqrt(z).imag))
        near_pole = np.array([complex(1., np.finfo(real).tiny), complex(2., -0.)], comp)
        for op, reference, values in [(cx.asin, np.arcsin, a), (cx.atanh, np.arctanh, near_pole)]:
            result = op(values, device=d)
            np.testing.assert_allclose(result, reference(values), rtol=16*np.finfo(real).eps)
        if d.fp64:
            with core.execution(device=d):
                x = np.array([1 + 2**-23], "f4")
                y = np.array([1 - 2**-23], "f4")
                r = ar.multiply_add(x, y, np.array([-1.]))
                assert isinstance(r, np.ndarray) and r[0] == -2**-46
                assert cx.sqrt(t.lazy(np.array([-1.], real))).eval()[0] == 1j


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_rounding_and_predicates(dtype):
    x = np.array([-2.5, -1.5, -.5, -0., 0., .5, 1.5, 2.5, np.inf, np.nan], dtype)
    np.testing.assert_array_equal(ar.rint(x), np.rint(x))
    np.testing.assert_array_equal(ar.signbit(ar.rint(x)), np.signbit(np.rint(x)))
    np.testing.assert_array_equal(ar.round(t.lazy(x)).eval(), ar.round(x))
    eps = np.finfo(dtype).eps
    a, b, c = dtype(1+eps), dtype(1-eps), dtype(-1.)
    assert ar.fma(a,b,c) == -(float(eps)**2)
    assert ar.multiply_add(a,b,c) == 0
    assert ar.floor_divide(-7., 3.) == -3 and ar.remainder(-7., 3.) == 2
    assert ar.ieee_remainder(7., 2.) == -1
    y = x[:8]
    assert np.signbit(ar.minimum(-0., 0.)) and not np.signbit(ar.maximum(-0., 0.))
    for name in ("copysign", "nextafter", "minimum", "maximum", "fmin", "fmax",
                 "equal", "not_equal", "less", "less_equal", "greater", "greater_equal"):
        op = getattr(ar,name)
        expected = getattr(np,name)(x,x[::-1])
        out = np.empty((x.size,2),expected.dtype)[:,1]
        assert op(t.lazy(x), x[::-1], out=out) is out
        np.testing.assert_array_equal(out,expected)
    mask = (t.lazy(y) < dtype(1)) & ~(t.lazy(y) == dtype(0))
    assert mask.dtype == np.dtype(bool)
    np.testing.assert_array_equal(ar.where(mask,y,-y).eval(), np.where((y<1)&(y!=0),y,-y))
    assert t.any(mask) and not t.all(mask)
    with pytest.raises(TypeError):
        bool(mask)
    with pytest.raises(TypeError):
        ar.where(x, x, x)
    with pytest.raises(TypeError):
        ar.less(x.astype("c8"), x)
    with pytest.raises(TypeError):
        el.sqrt(np.array([1j]), device="cpu")
    assert isinstance(el.sin(np.array(.5,dtype),device="cpu"),float)
    assert isinstance(ar.add(np.array(1.), np.array(1.),device="cpu"),float)


@pytest.mark.parametrize("d", ["cpu", *gpu.devices()])
def test_vector_outputs(d):
    host = np.arange(6, dtype="f4").reshape(2, 3)
    x = host if d == "cpu" else gpu.asarray(host, device=d)
    def allocate(shape, dt):
        return np.empty(shape, dt) if d == "cpu" else gpu.empty(shape, dt, device=d)

    def read(v):
        return v if d == "cpu" else v.numpy()

    scalar = allocate((), "f4")
    assert linalg.dot(x[0], x[1], out=scalar) is scalar
    assert read(scalar) == 14
    vector = allocate((4,), "f4")[::-2]
    assert linalg.matvec(x, x[0, ::-1], out=vector) is vector
    np.testing.assert_array_equal(read(vector), host @ host[0, ::-1])
    dst = allocate((), "c8")
    z = (host+1j).astype("c8")
    for op in (cx.dot, cx.vdot):
        assert op(z[0], z[1], out=dst) is dst
        np.testing.assert_equal(read(dst), op(z[0], z[1]))
    if d != "cpu":
        m, e = el.frexp(host)
        assert gpu.asarray(e, device=d).dtype == np.dtype("i4")
        result = el.ldexp(m, gpu.asarray(e, device=d))
        np.testing.assert_array_equal(result.numpy(), host)


@pytest.mark.parametrize("dtype", ["f4", "f8"])
def test_elementwise_destinations(dtype):
    """Exercise every elementwise entry with a lazy input and strided outputs."""
    from radix._expression import MULTI, OPS, PRODUCTS

    def outputs(value):
        return value if isinstance(value, tuple) else (value,)

    for mod in (ar, el, cx):
        x = np.array([[.125, .25, .5], [.5, .25, .125]], dtype)[:, ::-1]
        if mod == cx:
            x = x + 1j*x
        for name in mod.__all__:
            if name in ("BigInt", "FixedPoint") or name in PRODUCTS:
                continue
            op = getattr(mod, name)
            first = MULTI[name][0] if name in MULTI else name
            arity = OPS["ldexp" if first == "scalbn" else first][0]
            args = [x, x[-1], x[:, :1]][:arity]
            if name == "where":
                args[0] = x > .2
            elif name in ("scalbn", "ldexp"):
                args[1] = np.arange(3, dtype=np.int32)
            elif name.startswith("logical"):
                args = [v > .2 for v in args]
            expected = outputs(op(*args))
            out = tuple(np.empty(a.shape+(3,), a.dtype)[..., 1] for a in expected)
            result = outputs(op(*map(t.lazy, args), out=out if len(out) > 1 else out[0]))
            assert len(result) == len(out)
            for actual, reference, destination in zip(result, expected, out):
                assert actual is destination
                np.testing.assert_array_equal(actual, reference, err_msg=name)


def test_graph_boundaries():
    x = np.array([-0., 0., np.inf, -np.inf, np.nan, 1.5], "f4")
    a = t.lazy(x)
    assert not np.shares_memory(a.astype(x.dtype).eval(), x)
    assert a.astype(x.dtype, copy=False) is a
    f = np.where(ar.isfinite(a), a, np.float32(0))
    assert f.dtype == np.dtype("f4")
    np.testing.assert_array_equal(f.eval().view("u4"), np.array([-0., 0., 0., 0., 0., 1.5], "f4").view("u4"))
    assert core.full((3,), True).dtype == np.bool_
    y = np.arange(6, dtype="f4")
    borrowed = a + y
    y.resize((1, 6), refcheck=False)
    with pytest.raises(core.ShapeError):
        borrowed.eval()
    repeated = t.lazy(np.array([1.]))
    for _ in range(40):
        repeated = repeated + repeated
    np.testing.assert_array_equal(repeated.eval(), [2.**40])
    m = np.empty_like(x)
    with pytest.raises(core.ShapeError):
        el.sincos(x, out=(m, m))


def test_type_transitions():
    x=np.array([1.+2**-23],"f4")
    y=np.array([1.-2**-23],"f4")
    np.testing.assert_equal((t.lazy(x).astype("f8")*y-1.).eval(),[-2**-46])
    np.testing.assert_equal(((t.lazy(x)*y).astype("f8")-1.).eval(),[0.])
    for a in (x,x.astype("f8")):
        for b in (y,y.astype("f8")):
            for c in (np.float32(-1),np.float64(-1)):
                r=ar.multiply_add(a,b,c)
                dst=np.empty_like(r)
                assert ar.multiply_add(t.lazy(a),b,c,out=dst) is dst
                np.testing.assert_array_equal(dst,r)
    for dt in (np.bool_,np.int32):
        a=core.zeros((2,3),dt)
        assert a.dtype==dt and not a.any() and a.ctypes.data%64==0


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_extended_real(dtype):
    info = np.finfo(dtype)
    x = np.array([info.smallest_subnormal, info.tiny, -1., -.5, -0., 0., .5, 1., 2., info.max],dtype)
    mant, exp = el.frexp(x)
    assert mant.dtype==dtype and exp.dtype==np.int32
    np.testing.assert_array_equal(mant,np.frexp(x)[0])
    np.testing.assert_array_equal(exp,np.frexp(x)[1])
    np.testing.assert_array_equal(el.ldexp(mant,exp).view("u"+str(x.itemsize)),x.view("u"+str(x.itemsize)))
    with pytest.raises(TypeError):
        el.ldexp(x,x)
    a,b = np.empty_like(x),np.empty_like(x)
    af,bf = el.modf(t.lazy(x),out=(a,b))
    assert af is a and bf is b
    for got,want in zip((af,bf),np.modf(x)):
        np.testing.assert_array_equal(got,want)
    np.testing.assert_array_equal(el.sinpi(x[2:9]), [0,-1,0,0,1,0,0])
    np.testing.assert_array_equal(el.cospi(x[2:9]), [-1,0,1,1,0,-1,1])
    assert el.hypot(dtype(3),dtype(4))==5.
    np.testing.assert_array_equal(t.fuse(el.sincos)(x),[el.sin(x),el.cos(x)])


@pytest.mark.parametrize("dtype",[np.complex64,np.complex128])
def test_complex_family(dtype):
    a = np.array([.1+.2j,-.5-.25j,.8-.4j],dtype)
    for name in cx._elementwise:
        op = getattr(cx,name)
        if name in ("sincos", "pow", "add", "subtract", "multiply", "divide"):
            continue
        ref = getattr(np, {"negate":"negative","asin":"arcsin","acos":"arccos","atan":"arctan",
                           "asinh":"arcsinh","acosh":"arccosh","atanh":"arctanh"}.get(name,name))
        r = op(a)
        dst = np.empty_like(r)
        assert op(t.lazy(a),out=dst) is dst
        np.testing.assert_array_equal(dst,r)
        np.testing.assert_allclose(r,ref(a),rtol=16*np.finfo(dtype).eps,atol=4*np.finfo(dtype).eps)
    np.testing.assert_allclose(t.norm(a),np.linalg.norm(a),rtol=8*np.finfo(dtype).eps)
    assert t.norm(a,axis=(),keepdims=True).shape == a.shape


@pytest.mark.parametrize("d",gpu.devices(),ids=lambda d:getattr(d,"backend",None))
def test_public_operation_capabilities(d):
    z = np.array([-1+0j], dtype="c8")
    for name in ("elementary.sqrt", "radix.elementary.sqrt", "linalg.matmul", "arithmetic.abs"):
        status = gpu.explain(name, z.dtype, device=d)
        assert not status.supported and status.reason == "real inputs required"
    with pytest.raises(TypeError):
        el.sqrt(z, device=d)
    assert d.supports("sqrt", z.dtype) and d.supports("complex.sqrt", z.dtype)
    np.testing.assert_array_equal(cx.sqrt(z, device=d), [1j])
    assert d.supports("complex.real", "f4") and d.supports("arithmetic.isfinite", "c8")
    assert d.supports("arithmetic.where", "c8") and d.supports("tensor.sum", "c8")
    assert not d.supports("core.sum", "c8") and not d.supports("tensor.where", "c8")
    assert d.supports("gpu.empty", "i4") and not d.supports("core.empty", "i4")
    assert not d.supports("arithmetic.sin") and not d.supports("missing.sqrt")
    assert d.capabilities()["asarray"].supported


@pytest.mark.parametrize("d",gpu.devices(),ids=lambda d:getattr(d,"backend",None))
def test_views_masks_and_reductions(d):
    assert d.supports("sin") and d.supports("sum") and d.supports("where")
    assert d.supports("divide","f4")==d.accurate_divide
    assert d.supports("exp","f8")==d.fp64
    assert not gpu.supports("max","c8",device=d)
    assert gpu.explain("unknown",device=d).reason
    assert {r.backend for r in gpu.backend_status()}=={"opencl","cuda","hip","metal"}
    x=np.arange(12,dtype="f4").reshape(3,4)-4
    a=gpu.asarray(x,device=d)
    v=a[::-1,::2].T
    np.testing.assert_array_equal(v.numpy(),x[::-1,::2].T)
    assert v.strides==x[::-1,::2].T.strides
    b=gpu.full((3,8), -7, "f4", device=d)
    dst=b[:,::-2]
    assert ar.add(a,a,out=dst) is dst
    np.testing.assert_array_equal(dst.numpy(),x+x)
    np.testing.assert_array_equal(b[:,::2].numpy(),-7)
    with pytest.raises(ValueError):
        ar.add(a,a,out=a[0].broadcast_to(a.shape))
    a[:,::-1]=a
    np.testing.assert_array_equal(a.numpy(),x[:,::-1])
    a[:,::-1]=a
    mask=ar.isfinite(a)
    assert mask.dtype==bool and mask.nbytes==x.size
    assert isinstance(el.sin(t.lazy(a)), t.Expression)
    independent = t.lazy(a).astype(a.dtype).eval()
    assert independent._base is not a._base
    z = np.array([-0., 0., np.nan, np.inf, -1], "f4")
    resident = gpu.asarray(z, device=d)
    cleaned = t.fuse(lambda v: np.where(ar.isfinite(v), v, np.float32(0)))(resident)
    reference = np.where(np.isfinite(z), z, np.float32(0))
    np.testing.assert_array_equal(cleaned.numpy().view("u4"), reference.view("u4"))
    assert mask.all() and mask.any()
    mask=((a>np.float32(0)) & mask).eval()
    np.testing.assert_array_equal(mask.numpy(),x>0)
    np.testing.assert_array_equal(ar.where(mask,a,-a).eval().numpy(),abs(x))
    assert ar.where(mask,a,a,out=dst) is dst
    np.testing.assert_array_equal(dst.numpy(),x)
    for name in ("mean","min","max","prod","sum","norm"):
        op=getattr(t,name)
        r=op(v,axis=1,keepdims=True)
        ref=op(x[::-1,::2].T,axis=1,keepdims=True)
        np.testing.assert_allclose(r,ref,rtol=8*np.finfo("f4").eps)
        out=gpu.empty((2,1),"f4",device=d)
        assert op(v,axis=1,out=out,keepdims=True) is out
        np.testing.assert_allclose(out.numpy(),ref,rtol=8*np.finfo("f4").eps)
    e=gpu.empty((2,0),"f4",device=d)
    np.testing.assert_array_equal(e.prod(axis=1),np.ones(2))
    assert np.isnan(e.mean()) and e.norm()==0
    with pytest.raises(core.ShapeError):
        e.min()
    c=gpu.asarray((x+1j).astype("c8"),device=d)
    for name in ("mean","prod","norm"):
        np.testing.assert_allclose(getattr(c,name)(axis=-1),getattr(t,name)(c.numpy(),axis=-1),rtol=2.e-6)
    np.testing.assert_equal(cx.vdot(c.T, c.T), cx.vdot(c.numpy().T, c.numpy().T))
    result=gpu.empty((3,3),"f4",device=d)
    assert t.matmul(a,a.T,out=result) is result
    np.testing.assert_array_equal(result.numpy(),x@x.T)
    saved=a[:,1]
    del a
    gpu.clear_cache(d)
    np.testing.assert_array_equal(saved.numpy(),x[:,1])


@pytest.mark.parametrize("d",gpu.devices(),ids=lambda d:getattr(d,"backend",None))
def test_device_nextafter(d):
    tiny = np.finfo("f4").smallest_subnormal
    top = np.finfo("f4").max
    x = np.array([0., -0., 0., -0., tiny, -tiny, tiny, -tiny, 1., -1., 1., -1.,
                  top, -top, np.inf, -np.inf, np.nan, 0.], "f4")
    y = np.array([-0., 0., 1., -1., -1., 1., 1., -1., 2., -2., -1., 1.,
                  np.inf, -np.inf, 0., 0., 0., np.nan], "f4")
    with np.errstate(all="ignore"):
        expected = np.nextafter(x, y)
    actual = ar.nextafter(x, y, device=d)
    finite_inputs = ~np.isnan(expected)
    np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected))
    np.testing.assert_array_equal(actual[finite_inputs].view("u4"), expected[finite_inputs].view("u4"))


@pytest.mark.parametrize("d",gpu.devices(),ids=lambda d:getattr(d,"backend",None))
def test_extended_device(d):
    x=np.array([.125,.25,.5,.75],"f4")
    a=gpu.asarray(x,device=d)
    def graph(u):
        return (el.cbrt(u)+el.sinh(u)+el.cosh(u)+el.tanh(u)+el.asinh(u)+el.acosh(u+u+u+u+u+u+u+u)
                +el.atanh(u)+el.hypot(u,u)+el.sinpi(u)+el.cospi(u))
    def arithmetic(u):
        one=np.float32(1)
        return (ar.abs(u)+ar.fmod(u,u)+ar.floor(u)+ar.ceil(u)+ar.round(u)+ar.trunc(u)
                +ar.rint(u)+ar.fma(u,u,u)+ar.copysign(u,-u)+ar.nextafter(u,one)
                +ar.minimum(u,one)+ar.maximum(u,one)+ar.clip(u,-one,one)+ar.remainder(u,one))
    for fn in [graph,arithmetic]:
        np.testing.assert_allclose(t.fuse(fn)(a).numpy(),fn(x),rtol=16*np.finfo("f4").eps)
    m,e=el.frexp(a)
    assert e.dtype==np.int32
    np.testing.assert_array_equal(el.ldexp(m,e).numpy(),x)
    z=(x+1j*x).astype("c8")
    g=gpu.asarray(z,device=d)
    def analytic(u):
        return (cx.pow(u,u)+cx.sin(u)+cx.cos(u)+cx.tan(u)+cx.asin(u)+cx.acos(u)+cx.atan(u)
                +cx.sinh(u)+cx.cosh(u)+cx.tanh(u)+cx.asinh(u)+cx.acosh(u)+cx.atanh(u)
                +cx.log1p(u)+cx.expm1(u)+cx.log10(u)+cx.log2(u)+cx.exp2(u))
    np.testing.assert_allclose(t.fuse(analytic)(g).numpy(),analytic(z),rtol=2.e-5,atol=2.e-6)
