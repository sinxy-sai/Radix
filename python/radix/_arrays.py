"""The public dtype and layout rules live here, outside the C++ kernels."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .core import ShapeError

RealArray = NDArray[np.float32] | NDArray[np.float64]
ComplexArray = NDArray[np.complex64] | NDArray[np.complex128]


def _read(x: ArrayLike, rank: int | None, complex_ok: bool = False) -> np.ndarray:
    a = np.asarray(x)
    if rank is not None and a.ndim != rank:
        raise ShapeError(f"expected a {rank}-dimensional input, got {a.ndim}")
    if a.dtype.kind not in ("biufc" if complex_ok else "biuf"):
        raise TypeError(f"unsupported input dtype: {a.dtype}")
    return a


def _buffer(a: np.ndarray, dtype: type) -> np.ndarray:
    if a.dtype == dtype and a.flags.c_contiguous and a.flags.aligned:
        return a
    return np.require(a, dtype=dtype, requirements=["C", "A"])


def _single(a: np.ndarray) -> bool:
    return a.dtype.kind in "fc" and a.real.dtype.itemsize <= 4


def real(x: ArrayLike, rank: int | None = None) -> RealArray:
    a = _read(x, rank)
    return _buffer(a, np.float32 if _single(a) else np.float64)


def pair(x: ArrayLike, y: ArrayLike, rank: int) -> tuple[RealArray, RealArray]:
    a, b = _read(x, rank), _read(y, rank)
    dtype = np.float32 if _single(a) and _single(b) else np.float64
    return _buffer(a, dtype), _buffer(b, dtype)


def spectrum(x: ArrayLike) -> ComplexArray:
    a = _read(x, 1, complex_ok=True)
    return _buffer(a, np.complex64 if _single(a) else np.complex128)
