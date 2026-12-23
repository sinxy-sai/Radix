import gc
import math
import sys

import numpy as np
import pytest

from radix import arithmetic, core, elementary


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_real_properties(dtype):
    native = core.finfo(dtype)
    ref = np.finfo(dtype)
    assert native.dtype == np.dtype(dtype)
    assert native.bits == ref.bits
    assert native.digits == ref.nmant + 1
    assert native.accumulator_dtype == np.dtype(np.float64)
    for key in ("eps", "tiny", "smallest_subnormal", "max"):
        assert getattr(native, key) == float(getattr(ref, key))
    actual = core.constants(dtype)
    values = (math.pi, math.tau, math.e, math.log(2), math.sqrt(2))
    assert actual == tuple(float(dtype(x)) for x in values)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
@pytest.mark.parametrize("shape", [(), (0,), (2, 0, 3), (17,), (2, 3, 5)])
def test_zeros(shape, dtype):
    a = core.zeros(shape, dtype)
    assert a.dtype == dtype and a.shape == shape
    assert a.flags.writeable and a.flags.c_contiguous
    if a.size:
        assert core.alignment == 64 and a.ctypes.data % core.alignment == 0
    np.testing.assert_array_equal(a, np.zeros(shape, dtype=dtype))


def test_views_outlive_array_and_accept_non_aligned_start():
    a = core.zeros(np.int64(17))
    assert a.dtype == np.float64
    a[1:3] = [3, 4]
    view = a[1:3]
    del a
    gc.collect()
    assert view.ctypes.data % core.alignment != 0
    np.testing.assert_array_equal(arithmetic.multiply(view, 2), [6, 8])
    view[0] = 1
    np.testing.assert_array_equal(elementary.sqrt(view), [1, 2])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_aligned_native_results(dtype):
    a = np.arange(16, dtype=dtype).reshape(4, 4)
    results = (elementary.sqrt(a), arithmetic.add(a, a), elementary.pow(a, dtype(2)),
               elementary.sin(a[0]), elementary.exp(a[0]))
    for result in results:
        assert result.ctypes.data % core.alignment == 0
        assert result.flags.writeable and result.flags.c_contiguous


@pytest.mark.parametrize("dtype", [np.float16, np.int64, np.complex64, ">f8"])
def test_invalid_real_formats(dtype):
    with pytest.raises(TypeError):
        core.finfo(dtype)
    with pytest.raises(TypeError):
        core.constants(dtype)


def test_shape_and_allocation_errors():
    assert issubclass(core.ShapeError, ValueError)
    assert issubclass(core.SizeOverflowError, OverflowError)
    with pytest.raises(core.ShapeError):
        core.zeros((0, -1))
    with pytest.raises(TypeError):
        core.zeros(1.25)
    with pytest.raises(TypeError):
        core.zeros(1, np.int64)
    with pytest.raises(core.SizeOverflowError):
        core.zeros((sys.maxsize, 3))
    with pytest.raises(core.SizeOverflowError):
        core.zeros((0, sys.maxsize))
    with pytest.raises(core.SizeOverflowError):
        core.zeros(sys.maxsize // 8 + 1, np.float64)
    with pytest.raises(core.ShapeError):
        core.zeros((1,) * 100)
    with pytest.raises(core.ShapeError):
        arithmetic.add(np.zeros((3, 2)), np.zeros((2, 3)))
    with pytest.raises(core.ShapeError):
        elementary.pow([1, 2], [1, 2, 3])
