"""Direct collective entries share shapes, dtype and alias rules with typed programs."""

import inspect
import pickle

import numpy as np
import pytest

from radix import arithmetic, complex as cx, core, elementary, gpu, linalg, tensor as t


@pytest.mark.parametrize("module", [arithmetic, cx, core, elementary, gpu, linalg, t])
def test_public_inventory(module):
    assert len(module.__all__) == len(set(module.__all__))
    for name in module.__all__:
        assert not name.startswith("_")
        value = getattr(module, name)
        if callable(value):
            assert value.__module__ == module.__name__, name
            assert value.__doc__ and value.__name__ == name
            if not isinstance(value, type) or value in (arithmetic.BigInt, arithmetic.FixedPoint):
                assert inspect.signature(value)
            assert pickle.loads(pickle.dumps(value)) is value
    assert not set(t.__all__).intersection(core.__all__)
    assert not set(t.__all__).intersection(arithmetic.__all__)
    assert hasattr(core, "thread_limit") and not hasattr(linalg, "thread_limit")
    assert tuple(inspect.signature(t.plan).parameters) == ("expr", "device", "out")


@pytest.mark.parametrize("name", ["sum","mean","norm","min","max","prod","dot","vdot","matvec","vecmat","matmul"])
def test_collective_entry(name):
    op = getattr(t,name)
    assert op.__doc__ and op.__module__ == t.__name__
    assert op.__name__ == op.__qualname__ == name
    assert inspect.signature(op) and pickle.loads(pickle.dumps(op)) is op


def bits(x):
    return np.ascontiguousarray(x).view("u1")


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_axis_reductions(dtype):
    rng = np.random.default_rng(722)
    base = rng.uniform(.97,1.03,(7,9,5)).astype(dtype)
    if base.dtype.kind == "c":
        base.imag = rng.uniform(-.03,.03,base.shape)
    for name in ("sum","mean","prod","norm","min","max"):
        if base.dtype.kind == "c" and name in ("min","max"):
            continue
        op = getattr(t,name)
        for x in (base,base[::-1,1::2,::-1].T,np.broadcast_to(base[0],base.shape)):
            for axis in (None, -1, (0,2), (), np.int32(1)):
                for keep in (False, True):
                    actual = op(x,axis=axis,keepdims=keep,device="cpu")
                    ref = op(t.lazy(x),axis,keepdims=keep).eval()
                    assert actual.shape == np.shape(ref)
                    assert actual.dtype == (x.real.dtype if name=="norm" else x.dtype)
                    np.testing.assert_array_equal(bits(actual),bits(np.asarray(ref,dtype=actual.dtype)))
                    dst = np.empty_like(actual)
                    assert op(x,axis,out=dst,keepdims=keep) is dst
                    np.testing.assert_array_equal(bits(actual),bits(dst))
                    if axis is None and not keep:
                        assert type(op(x)) is actual.dtype.type
                        np.testing.assert_array_equal(bits(op(x)),bits(actual))


@pytest.mark.parametrize("dtype", [np.float32,np.float64,np.complex64,np.complex128])
def test_product_forms(dtype):
    rng = np.random.default_rng(55221)
    a,b = rng.normal(size=(2,11,11)).astype(dtype)
    if a.dtype.kind == "c":
        a.imag,b.imag = rng.normal(size=(2,11,11))
    for op,left,right in ((t.vdot,a[::-1],b.T),(t.dot,a[:,2],b[3,::-1]),
                          (t.matvec,a,b[:,0]),(t.matmul,a[::-1],b.T)):
        actual = op(left,right)
        expected = np.asarray(op(t.lazy(left),right).eval(),dtype=dtype)
        assert actual.dtype == dtype
        np.testing.assert_array_equal(bits(actual),bits(expected))
        out = np.empty_like(expected)
        assert op(left,right,out=out) is out
        np.testing.assert_array_equal(bits(actual),bits(out))
    np.testing.assert_equal((t.lazy(a) @ b[0]).eval(),t.matvec(a,b[0]))
    np.testing.assert_equal((t.lazy(a[0]) @ b[0]).eval(),t.dot(a[0],b[0]))
    np.testing.assert_equal(np.matmul(t.lazy(a), b[0]).eval(), t.matvec(a, b[0]))
    out = np.empty(a.shape[0], dtype=dtype)
    assert np.matmul(t.lazy(a), b[0], out=out) is out
    np.testing.assert_array_equal(out, t.matvec(a, b[0]))


def test_keyword_and_layout_fallback():
    a = np.arange(12,dtype="f8").reshape(3,4)
    np.testing.assert_equal(t.mean(a.astype(">f8"),0),a.mean(0))
    for fn in (t.sum, t.min, t.mean, t.norm):
        with pytest.raises(TypeError):
            fn(a,0,axis=1)
        with pytest.raises(TypeError):
            fn(a,unknown=True)
        with pytest.raises(core.ShapeError):
            fn(a,(0,-2))
        result = np.zeros((3,2))[:,1]
        assert fn(a,1,out=result) is result
        np.testing.assert_equal(result,fn(a,1))
    np.testing.assert_equal(t.vdot(np.ones(3,"f4"),np.ones(3,"f8")),3.)
