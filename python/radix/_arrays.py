"""Input precision, broadcasting and output shape for real elementwise kernels."""

from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .core import ShapeError

RealArray = NDArray[np.float32] | NDArray[np.float64]
_PYTHON_SCALARS = (int, float, bool)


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


def _restore(a: RealArray, shape: tuple[int, ...]) -> RealArray | float:
    if not shape:
        return float(a[0])
    return a if a.shape == shape else a.reshape(shape)


def unary(fn: Callable, x: ArrayLike) -> RealArray | float:
    if type(x) in _PYTHON_SCALARS:
        return fn(float(x))
    a = _read(x)
    return _restore(fn(_buffer(a, np.float32 if _single(a) else np.float64)), a.shape)


def binary(fn: Callable, x: ArrayLike, y: ArrayLike) -> RealArray | float:
    if type(x) in _PYTHON_SCALARS and type(y) in _PYTHON_SCALARS:
        return fn(float(x), float(y))
    a, b = _read(x), _read(y)
    dtype = np.float32 if _single(a) and _single(b) else np.float64
    shape = a.shape
    if a.shape != b.shape:
        try:
            shape = np.broadcast_shapes(a.shape, b.shape)
        except ValueError as exc:
            raise ShapeError(str(exc)) from exc
        # A single element broadcasts in C++ without expanding its storage.
        if a.size != 1 and a.shape != shape:
            a = np.broadcast_to(a, shape)
        if b.size != 1 and b.shape != shape:
            b = np.broadcast_to(b, shape)
    return _restore(fn(_buffer(a, dtype), _buffer(b, dtype)), shape)
