import numpy as np
import pytest

from radix import signal


def test_correlation_preserves_sign_and_kernel_orientation():
    # An asymmetric kernel distinguishes correlation from convolution.
    src = np.array([[2, 5, 1]], dtype=np.uint8)
    result = signal.correlate2d(src, [[-1, 0, 1]])
    np.testing.assert_array_equal(result, [[3, -1, -4]])
    assert result.dtype == np.float64
    assert signal.correlate2d(np.empty((0, 4)), [[1]]).shape == (0, 4)


def test_correlation_large_kernel_and_edges():
    rng = np.random.default_rng(22)
    src = rng.normal(size=(2, 4))
    kernel = rng.normal(size=(5, 3))
    padded = np.pad(src, ((2, 2), (1, 1)), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, kernel.shape)
    ref = (windows * kernel).sum(axis=(-1, -2))
    np.testing.assert_allclose(signal.correlate2d(src, kernel), ref, atol=1e-14)


@pytest.mark.parametrize("size", [1, 2, 4, 8, 32, 256, 1024, 4096])
def test_fft(size):
    rng = np.random.default_rng(23)
    x = rng.normal(size=size) + 1j * rng.normal(size=size)
    original = x.copy()
    spectrum = signal.fft(x)
    assert spectrum.dtype == np.complex128
    np.testing.assert_array_equal(x, original)
    np.testing.assert_allclose(spectrum, np.fft.fft(x), rtol=1e-12, atol=5e-13)
    np.testing.assert_allclose(signal.ifft(spectrum), x, atol=1e-13)
    np.testing.assert_allclose(signal.ifft(x), np.fft.ifft(x), atol=1e-13)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_correlation_cancellation(dtype):
    a = np.array([[1e16, 1., -1e16]], dtype=dtype)
    out = signal.correlate2d(a, np.ones_like(a))
    assert out[0, 1] == 1 and out.dtype == dtype


@pytest.mark.parametrize("dtype", [np.float32, np.complex64])
def test_single_precision_fft(dtype):
    x = np.arange(32, dtype=dtype)[::-1]
    spectrum = signal.fft(x)
    assert spectrum.dtype == np.complex64
    np.testing.assert_allclose(spectrum, np.fft.fft(x), rtol=2e-6, atol=2e-5)
    np.testing.assert_allclose(signal.ifft(spectrum), x, atol=5e-6)
