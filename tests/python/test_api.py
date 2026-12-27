import gc
from importlib.metadata import version
import os
from typing import get_type_hints

import numpy as np
import pytest

import radix
from radix import arithmetic as ar, core, elementary as el


def test_public_api():
    assert version("radix-math") == radix.__version__ == "0.5.0.dev23"
    assert isinstance(core.fma_enabled, bool)
    assert not core.fma_enabled or core.backend in ("avx2", "avx512")
    if os.getenv("RADIX_DISABLE_FMA") == "1" or os.getenv("RADIX_DISABLE_SIMD") == "1":
        assert not core.fma_enabled
    assert set(radix.__all__) == {"__version__", "core", "tensor", "arithmetic", "elementary", "linalg", "gpu", "complex"}
    assert not hasattr(radix, "sqrt")
    assert not hasattr(radix, "signal")


def test_resolvable_public_annotations():
    # Runtime inspection must still work after public re-exports and the
    # deferred imports used to separate arrays from tensor planning.
    for obj in (core.astype, core.schedule, radix.gpu.plan, radix.gpu.asarray, radix.gpu.Array.fill,
                radix.tensor.Expression.__init__, radix.tensor.Expression.eval, radix.tensor.lazy,
                radix.tensor.evaluate, radix.tensor.ExecutionPlan, radix.tensor.ExecutionPlan.bind):
        assert get_type_hints(obj), obj


def test_outputs_own_their_native_storage():
    col = ar.multiply([[1, 2], [3, 4]], [5, 6])[:, 0]
    part = el.pow([1, 2, 3, 4], 2)[1:]
    gc.collect()
    np.testing.assert_array_equal(col, [5, 15])
    np.testing.assert_array_equal(part, [4, 9, 16])
    col[1] = 5
    assert col[1] == 5


@pytest.mark.parametrize("x", [1j, ["1.0"], np.array([None]), np.array([], dtype="complex64")])
def test_invalid_kind(x):
    for fn in (el.sqrt, el.cos, ar.abs):
        with pytest.raises(TypeError):
            fn(x)
    with pytest.raises(TypeError):
        ar.add(1, x)


def test_layout_conversion():
    x = np.ndarray((3,), dtype=np.float64, buffer=bytearray(25), offset=1)
    x[:] = [1.5, 2.5, 3.5]
    x.setflags(write=False)
    np.testing.assert_equal(ar.add(x, x[::-1]), [5, 5, 5])
    np.testing.assert_equal(el.sqrt(np.array([1, 4], dtype=">f8")), [1, 2])
    np.testing.assert_equal(el.exp(np.empty((2, 0, 3))).shape, (2, 0, 3))
    assert el.log(np.array(1, np.float32)) == 0.0
    assert ar.multiply(np.ones(1), 2).shape == (1,)


def test_precision_and_shapes():
    a = np.arange(6, dtype=np.float32).reshape(2, 3)
    assert ar.add(a, np.float32(2)).dtype == np.float32
    assert ar.add(a, 2).dtype == np.float64
    assert ar.subtract(a, a.astype(np.float16)).dtype == np.float32
    assert ar.multiply(a, a.astype(int)).dtype == np.float64
    assert el.sin([1, 2]).dtype == np.float64
    assert el.cos(a.astype(np.float16)).dtype == np.float32
    assert isinstance(ar.add(np.float32(1), np.float32(2)), float)
    with pytest.raises(core.ShapeError):
        ar.divide(a, np.ones((3, 2)))
    assert ar.multiply(1, np.empty((3, 0))).shape == (3, 0)
    assert el.pow(np.ones((1, 1)), np.empty((0,))).shape == (1, 0)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_direct_array_broadcast_and_storage(dtype):
    x = np.arange(9, dtype=dtype)
    np.testing.assert_array_equal(ar.add(x[:, None], x[None, :]), x[:, None] + x[None, :])
    assert ar.add(x[:1].reshape(1, 1, 1), x[:1]).shape == (1, 1, 1)
    assert ar.add(x[:1], x[:1].reshape(1, 1, 1)).shape == (1, 1, 1)
    assert ar.add(x[:0], x[:1].reshape(1, 1)).shape == (1, 0)
    assert isinstance(ar.divide(np.array(7, dtype), np.array(2, dtype)), float)
    for n in (1, 8, 9, 16, 17, 63, 1000, 4096, 16384, 16385):
        a = np.arange(n, dtype=dtype)
        a.setflags(write=False)
        result = ar.multiply(a, a)
        view = result[::2]
        del result
        for _ in range(3):
            scratch = ar.add(a, a)
            scratch.fill(-1)
            del scratch
        np.testing.assert_array_equal(view, a[::2] ** 2)
        restored = core.zeros(n, dtype)
        assert restored.ctypes.data % 64 == 0 and not restored.any()
