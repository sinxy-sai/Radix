"""Input precision, broadcasting and output shape for real elementwise kernels."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

RealArray = NDArray[np.float32] | NDArray[np.float64]


def _read(x: ArrayLike) -> np.ndarray:
    a = np.asarray(x)
    if a.dtype.kind not in "biuf":
        raise TypeError(f"unsupported real input dtype: {a.dtype}")
    return a


def _single(a: np.ndarray) -> bool:
    return a.dtype.kind == "f" and a.dtype.itemsize <= 4


def _buffer(a: np.ndarray, dtype: type) -> np.ndarray:
    if a.dtype == dtype and a.flags.c_contiguous and a.flags.aligned:
        return a
    return np.require(a, dtype=dtype, requirements=["C", "A"])


def _borrow(a: np.ndarray, dtype: type) -> RealArray:
    """Keep transposes, negative steps and repeated axes as views."""
    if a.dtype == dtype and a.flags.aligned:
        return a
    return np.require(a, dtype=dtype, requirements=["A"])


def unary(x: ArrayLike) -> RealArray:
    a = _read(x)
    return _borrow(a, np.float32 if _single(a) else np.float64)


def binary(x: ArrayLike, y: ArrayLike) -> tuple[RealArray, RealArray]:
    """Promote each original input once. Core handles shape and broadcasting."""
    a, b = _read(x), _read(y)
    dtype = np.float32 if _single(a) and _single(b) else np.float64
    return _borrow(a, dtype), _borrow(b, dtype)


def ternary(x: ArrayLike, y: ArrayLike, z: ArrayLike) -> tuple[RealArray, RealArray, RealArray]:
    a, b, c = _read(x), _read(y), _read(z)
    dtype = np.float32 if _single(a) and _single(b) and _single(c) else np.float64
    return _borrow(a, dtype), _borrow(b, dtype), _borrow(c, dtype)
