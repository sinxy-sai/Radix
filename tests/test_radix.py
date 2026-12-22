import gc
import math

import numpy as np
import pytest

import radix


def test_sqrt_boundaries():
    tiny = np.finfo(np.float64).smallest_subnormal
    for x in (0.0, 1.0, 2.0, 9.0, tiny, np.finfo(float).max, math.inf):
        assert radix.sqrt(x) == math.sqrt(x)
    assert math.copysign(1, radix.sqrt(-0.0)) == -1
    for x in (-1, -math.inf, math.nan):
        assert math.isnan(radix.sqrt(x))


def test_sqrt_near_powers_of_two():
    for exp in range(-1074, 1024):
        x = math.ldexp(1.0, exp)
        for value in (math.nextafter(x, 0.0), x, math.nextafter(x, math.inf)):
            assert radix.sqrt(value) == math.sqrt(value)


def test_vectors_and_cancellation():
    assert radix.sum([]) == radix.dot([], []) == radix.norm([]) == 0.0
    assert radix.sum([1e16, 1, -1e16]) == 1.0
    assert radix.dot([1e16, 1, -1e16], (1, 1, 1)) == 1.0
    assert radix.dot(a=[1, 2, 3], b=[4, 5, 6]) == 32
    assert radix.sum([math.inf, 1]) == math.inf
    assert math.isnan(radix.sum([math.inf, -math.inf]))
    assert math.isnan(radix.dot([math.inf], [0]))
    assert math.isnan(radix.norm([math.nan]))
    assert radix.norm([math.nan, math.inf]) == math.inf


@pytest.mark.parametrize("scale", [1.0, 1e-300, 1e300])
def test_scaled_norm(scale):
    x = [3 * scale, 4 * scale]
    assert math.isclose(radix.norm(x), math.hypot(*x), rel_tol=2e-15)


def test_strides_types_and_readonly():
    x = np.arange(15, dtype=np.int32)[::-2]
    y = np.linspace(-3, 4, len(x), dtype=np.float32)
    y.setflags(write=False)
    assert radix.dot(x, y) == np.dot(x.astype(float), y.astype(float))
    z = np.ndarray((3,), dtype=np.float64, buffer=bytearray(25), offset=1)
    z[:] = [1.5, 2.5, 3.5]
    assert radix.sum(z) == 7.5
    assert radix.sum(np.array([1, 2], dtype=">f8")) == 3


@pytest.mark.parametrize("m,k,n", [(2, 3, 5), (8, 11, 2), (0, 3, 5), (3, 0, 5), (2, 3, 0)])
def test_matmul(m, k, n):
    rng = np.random.default_rng(21)
    a = rng.normal(size=(k, m)).T
    b = rng.normal(size=(k, n))[:, ::-1]
    c = radix.matmul(a, b)
    assert c.shape == (m, n)
    assert c.dtype == np.float64
    np.testing.assert_allclose(c, a @ b, rtol=1e-13, atol=1e-13)


def test_outputs_own_their_native_storage():
    col = radix.matmul([[1, 2], [3, 4]], [[5], [6]])[:, 0]
    part = radix.fft([1, 2, 3, 4])[1:]
    gc.collect()
    np.testing.assert_array_equal(col, [17, 39])
    np.testing.assert_allclose(part, [-2 + 2j, -2, -2 - 2j])
    col[1] = 5
    assert col[1] == 5


def test_correlation_preserves_sign_and_kernel_orientation():
    # An asymmetric kernel distinguishes correlation from convolution.
    src = np.array([[2, 5, 1]], dtype=np.uint8)
    result = radix.correlate2d(src, [[-1, 0, 1]])
    np.testing.assert_array_equal(result, [[3, -1, -4]])
    assert result.dtype == np.float64
    assert radix.correlate2d(np.empty((0, 4)), [[1]]).shape == (0, 4)


def test_correlation_large_kernel_and_edges():
    rng = np.random.default_rng(22)
    src = rng.normal(size=(2, 4))
    kernel = rng.normal(size=(5, 3))
    padded = np.pad(src, ((2, 2), (1, 1)), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, kernel.shape)
    ref = (windows * kernel).sum(axis=(-1, -2))
    np.testing.assert_allclose(radix.correlate2d(src, kernel), ref, atol=1e-14)


@pytest.mark.parametrize("size", [1, 2, 4, 8, 32, 256, 1024, 4096])
def test_fft(size):
    rng = np.random.default_rng(23)
    x = rng.normal(size=size) + 1j * rng.normal(size=size)
    original = x.copy()
    spectrum = radix.fft(x)
    assert spectrum.dtype == np.complex128
    np.testing.assert_array_equal(x, original)
    np.testing.assert_allclose(spectrum, np.fft.fft(x), rtol=1e-12, atol=5e-13)
    np.testing.assert_allclose(radix.ifft(spectrum), x, atol=1e-13)
    np.testing.assert_allclose(radix.ifft(x), np.fft.ifft(x), atol=1e-13)


@pytest.mark.parametrize("fn,args,error", [
    (radix.dot, ([1], [2, 3]), ValueError),
    (radix.norm, ([[1]],), ValueError),
    (radix.sum, ([1j],), TypeError),
    (radix.sum, (["3", "4"],), TypeError),
    (radix.matmul, ([1], [1]), ValueError),
    (radix.matmul, ([[1, 2]], [[3]]), ValueError),
    (radix.correlate2d, ([[1]], [[1, 2]]), ValueError),
    (radix.correlate2d, ([[1]], np.empty((0, 3))), ValueError),
    (radix.fft, ([],), ValueError),
    (radix.fft, ([1, 2, 3],), ValueError),
    (radix.ifft, (np.zeros((2, 2)),), ValueError),
    (radix.ifft, (np.zeros(6),), ValueError),
])
def test_invalid_input(fn, args, error):
    with pytest.raises(error):
        fn(*args)
