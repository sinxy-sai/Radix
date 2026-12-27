import operator
import pickle

import numpy as np
import pytest

from radix import core, elementary, gpu, tensor


devices = gpu.devices()


@pytest.mark.parametrize("device", devices, ids=lambda d: getattr(d, "name", None))
def test_device_as_index_and_execution_target(device):
    assert operator.index(device) == device.index
    assert devices[device] == pickle.loads(pickle.dumps(device)) == device
    assert device.supports("sqrt") == gpu.supports("sqrt", device=device.index)
    x = np.arange(16, dtype=np.float32)
    with core.execution(device=device):
        a = gpu.asarray(x)
        assert a.device == device.index
        out = gpu.empty(x.shape, x.dtype)
        assert elementary.sqrt(a, out=out, device=device) is out
        np.testing.assert_allclose(out.numpy(), np.sqrt(x), rtol=2e-6)


def test_selection():
    with pytest.raises(ValueError):
        with core.execution(device=f"gpu:{len(devices)}"):
            pass
    if len(devices) > 1:
        a, b = (gpu.asarray(np.ones(8, dtype="f4"), device=i) for i in range(2))
        with pytest.raises(ValueError):
            (a + b).eval()
        with pytest.raises(ValueError):
            gpu.asarray(a, device=1)


@pytest.mark.parametrize("device", devices, ids=lambda d: getattr(d, "name", None))
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_device(device, dtype):
    if dtype is np.float64 and not device.fp64:
        pytest.skip("no native double precision")
    gen = np.random.default_rng(199)
    x = gen.normal(size=(13,17,137)).astype(dtype)[:, ::-1, :]
    y = gen.uniform(.1,1,size=137).astype(dtype)
    z = gen.normal(size=(13,1,1)).astype(dtype)
    with core.execution(device=f"gpu:{device.index}"):
        a, b, c = map(gpu.asarray, (x, y, z))
        assert a.shape == x.shape and a.dtype == x.dtype and a.nbytes == x.nbytes and a.device == device.index
        np.testing.assert_array_equal(a.numpy(), x)
        fused = (a*b + c).eval()
        assert isinstance(fused, gpu.Array)
        gpu.synchronize()
        np.testing.assert_array_equal(fused.numpy(), x*y + z)
        np.testing.assert_array_equal((tensor.lazy(x)*y + z).eval(), x*y + z)
        if dtype is np.float64 or device.accurate_divide:
            np.testing.assert_array_equal((-(a-c)/b).eval().numpy(), -(x-z)/y)
        np.testing.assert_allclose(np.sqrt(b).eval().numpy(), np.sqrt(y), rtol=4*np.finfo(dtype).eps)
        with pytest.raises(ValueError):
            (a*b).eval(device="cpu")
        e = np.finfo(dtype).eps
        u, v = dtype(1+e), dtype(1-e)
        values = np.array([u, np.finfo(dtype).smallest_subnormal, -0.], dtype)
        g = gpu.asarray(values)
        np.testing.assert_array_equal((g*v+dtype(-1)).eval().numpy(), values*v+dtype(-1))
        np.testing.assert_array_equal((g*dtype(1)).eval().numpy().tobytes(), values.tobytes())
        empty = gpu.asarray(np.empty((3,0), dtype=dtype))
        assert (empty+empty).eval().numpy().shape == (3,0)
        if not device.fp64:
            return
        np.testing.assert_array_equal(empty.sum(1), np.zeros(3,dtype=dtype))
        for axis in (None, (0,-1), 1, ()):
            expected = tensor.sum(x, axis, keepdims=True, device="cpu")
            np.testing.assert_array_equal(a.sum(axis,keepdims=True), expected)
        np.testing.assert_array_equal(tensor.sum(a*b+c, -1), tensor.sum(x*y+z, -1, device="cpu"))
        np.testing.assert_array_equal(tensor.sum(tensor.lazy(x)*y+z, -1), tensor.sum(x*y+z, -1, device="cpu"))
        hard = np.tile([1.e20,1.,-1.e20,1.e-35,0.,0.], (9,1)).astype(dtype)
        hard[:4,0] = [np.nan, np.inf, -np.inf, np.finfo(dtype).max]
        hard[3,1] = np.finfo(dtype).max
        hard[4,2] = -np.inf
        hard[4,1] = np.inf
        np.testing.assert_array_equal(gpu.asarray(hard).sum(1), tensor.sum(hard,1,device="cpu"))
