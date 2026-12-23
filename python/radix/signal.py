"""Discrete transforms and real two-dimensional correlation."""

from numpy.typing import ArrayLike

from ._arrays import ComplexArray, RealArray, pair, spectrum
from ._core import signal as _native


def correlate2d(image: ArrayLike, kernel: ArrayLike) -> RealArray:
    """Same-size correlation with an odd, unflipped kernel and replicated edges."""
    return _native.correlate2d(*pair(image, kernel, 2))


def fft(x: ArrayLike) -> ComplexArray:
    """Forward FFT (unscaled) for a positive power-of-two length."""
    return _native.fft(spectrum(x))


def ifft(x: ArrayLike) -> ComplexArray:
    """Inverse FFT (scaled by 1/N) for a positive power-of-two length."""
    return _native.ifft(spectrum(x))
