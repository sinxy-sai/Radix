"""Axis kernels must preserve signed zeros and the result of the exact scalar path."""

import math

import numpy as np
import pytest

from radix import core, tensor


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("simd", ["auto", "avx2"])
def test_column_reductions(dtype, simd):
    info = np.finfo(dtype)
    rng = np.random.default_rng(877)
    for m, n in ((4, 8), (15, 16), (39, 67), (64, 128), (513, 269), (4097, 35)):
        a = rng.uniform(.99, 1.01, (m, n + 3)).astype(dtype)[:, 1:n+1]
        a[:, 0::13] = 0
        a[-1, 0::13] = -0.
        a[:4, 1] = [np.nan, 2., np.inf, 1.]
        a[:4, 2] = [info.max, info.max, -info.max, -info.max]
        a[:4, 3] = [info.tiny, info.smallest_subnormal, -info.tiny, -0.]
        a[:4, 4] = [1., info.eps / 2, info.smallest_subnormal, 0.]
        a[:4, 5] = [np.inf, -np.inf, -1., np.nan]
        a[:, 6] = info.smallest_subnormal
        a[:, 7] = -0.
        a[-1, 7] = 0.
        for x in (a, a[::-1]):
            for op in (tensor.sum, tensor.norm, tensor.mean, tensor.min, tensor.max, tensor.prod):
                with core.execution(threads=1, simd="scalar"):
                    expected = op(x, axis=0)
                with core.execution(threads=4, simd=simd):
                    actual = op(x, axis=0)
                np.testing.assert_array_equal(actual, expected, err_msg=op.__name__)
                zero = expected == 0
                np.testing.assert_array_equal(np.signbit(actual[zero]), np.signbit(expected[zero]))


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_repeated_axes(dtype):
    count = 2**32 + 1
    base = np.array([[1., 3.], [-1., -2.], [2., 0.]], dtype=dtype)
    if base.dtype.kind == "c":
        base.imag = -base.real
    view = np.broadcast_to(base[::-1, None, :], (3, count, 2))
    for fn in (tensor.sum, tensor.mean):
        full = fn(view, axis=(0, 1))
        ref = fn(base, axis=0)
        if fn is tensor.sum:
            ref = np.asarray([dtype(v * count) for v in ref.tolist()])
        np.testing.assert_array_equal(full, ref)
        np.testing.assert_array_equal(fn(view, axis=1), base[::-1] if fn is tensor.mean
                                      else (base[::-1] * float(count)).astype(dtype))
    if base.dtype.kind != "c":
        np.testing.assert_equal(tensor.norm(view), dtype(math.sqrt(19 * count)))
        np.testing.assert_equal(tensor.min(view), dtype(-2.))
        np.testing.assert_equal(tensor.max(view), dtype(3.))
        both = np.broadcast_to(np.array([np.nan, np.inf], dtype), (count, 2))
        assert tensor.norm(both) == math.inf


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_repetition_precedes_rounding(dtype):
    # Three copies move an exact halfway case to the other side of a
    # midpoint. Rounding each two-term sum first would give exactly 3.
    eps = np.finfo(dtype).eps
    pair = np.array([1., eps / 2], dtype)
    a = np.broadcast_to(pair[:, None], (2, 3))
    expected = np.nextafter(dtype(3.), dtype(4.))
    assert tensor.sum(a) == expected
    assert tensor.sum(a.T) == expected
