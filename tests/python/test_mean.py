"""A mean is an exact sum divided once on the destination lattice."""

import numpy as np
import pytest

from radix import core, gpu, linalg, tensor


def cases(dtype, n):
    f = np.finfo(dtype)
    rows = np.zeros((7, n), dtype)
    rows[:3, :2] = n, n * f.eps / 2
    rows[0, 2], rows[1, 2] = f.smallest_subnormal, -f.smallest_subnormal
    rows[3] = f.max
    rows[4, :3] = f.max, f.max, -f.max
    rows[5, :2] = -f.smallest_subnormal, 0
    rows[6, :2] = -f.max, f.max
    expected = np.array([1 + f.eps, 1, 1, f.max, f.max / dtype(n), -0., 0.], dtype)
    return rows, expected


def identical(actual, expected):
    actual, expected = np.asarray(actual), np.asarray(expected)
    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual.view(f"u{actual.itemsize}"), expected.view(f"u{expected.itemsize}"))


@pytest.mark.parametrize("n", [3, 37, 257, 65537])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_mean_single_rounding(n, dtype):
    data, expected = cases(dtype, n)
    for x in (data, data[:, ::-1], data.T.copy().T):
        identical(tensor.mean(x, 1, device="cpu"), expected)
    z = np.empty(data.shape, np.complex64 if dtype == np.float32 else np.complex128)
    z.real, z.imag = data, data[::-1]
    actual = tensor.mean(z, 1, device="cpu")
    identical(actual.real, expected)
    identical(actual.imag, expected[::-1])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("n", [3, 32, 4097])
def test_vector_mean(n, dtype):
    data, expected = cases(dtype, n)
    out = np.empty((), dtype=dtype)
    for order in (data, data[:, ::-1], data.T.copy().T):
        for row, target in zip(order, expected, strict=True):
            value = linalg.mean(row)
            assert type(value) is float
            identical(dtype(value), target)
            assert linalg.mean(row, out=out, device="cpu") is out
            identical(out, target)
    expr = linalg.mean(tensor.lazy(data[0]) + dtype(0))
    assert isinstance(expr, tensor.Expression)
    assert expr.dtype == dtype and expr.shape == ()
    assert tensor.evaluate(expr, device="cpu", out=out) is out
    identical(out, expected[0])
    assert np.isnan(linalg.mean(np.empty(0, dtype=dtype)))


def test_vector_mean_contract():
    assert linalg.mean(x=[1, 2]) == 1.5
    assert linalg.mean(np.array([1, 2, 3], dtype=">f8")) == 2.
    with pytest.raises(core.ShapeError):
        linalg.mean(np.ones((2, 3)))
    with pytest.raises(TypeError):
        linalg.mean([1j])
    with pytest.raises(TypeError):
        linalg.mean(np.ones(3), axis=0)
    with pytest.raises(core.ShapeError):
        linalg.mean(np.ones(3), out=np.empty(1))


@pytest.mark.parametrize("device", gpu.devices(), ids=lambda d: getattr(d, "backend", None))
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_device_mean(device, dtype):
    if dtype is np.float64 and not device.fp64:
        pytest.skip("requires binary64")
    for n in (3, 16391):
        data, expected = cases(dtype, n)
        x = gpu.asarray(data, device=device)
        if n == 3:
            row = x[0, ::-1]
            assert gpu.plan("linalg.mean", row).shape == ()
            identical(dtype(linalg.mean(row)), expected[0])
        actual = tensor.plan(tensor.lazy(x[:, ::-1]).mean(1))()
        identical(actual.numpy(), expected)
        repeated = x.broadcast_to((5, *data.shape))
        identical(tensor.mean(repeated, (0, 2)), expected)
        with np.errstate(all="ignore"):
            assert np.all(np.isnan(tensor.mean(x[:, :0], 1)))
    z = np.empty(data.shape, np.complex64 if dtype == np.float32 else np.complex128)
    z.real, z.imag = data, data[::-1]
    actual = tensor.mean(gpu.asarray(z, device=device), 1)
    identical(actual.real, expected)
    identical(actual.imag, expected[::-1])
