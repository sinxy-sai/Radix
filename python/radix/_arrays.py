"""Input precision, broadcasting and output shape for real elementwise kernels."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .core import _result_type

RealArray = NDArray[np.float32] | NDArray[np.float64]


def _read(x: ArrayLike) -> np.ndarray:
    a = np.asarray(x)
    if a.dtype.kind not in "biuf":
        raise TypeError(f"unsupported real input dtype: {a.dtype}")
    return a


def _buffer(a: np.ndarray, dtype: np.dtype) -> np.ndarray:
    if a.dtype == dtype and a.flags.c_contiguous and a.flags.aligned:
        return a
    return np.require(a, dtype=dtype, requirements=["C", "A"])


def _borrow(a: np.ndarray, dtype: np.dtype) -> RealArray:
    """Keep transposes, negative steps and repeated axes as views."""
    if a.dtype == dtype and a.flags.aligned:
        return a
    return np.require(a, dtype=dtype, requirements=["A"])


def unary(x: ArrayLike) -> RealArray:
    a = _read(x)
    return _borrow(a, _result_type((a.dtype,)))


def binary(x: ArrayLike, y: ArrayLike) -> tuple[RealArray, RealArray]:
    """Promote each original input once. Core handles shape and broadcasting."""
    a, b = _read(x), _read(y)
    dtype = _result_type((a.dtype, b.dtype))
    return _borrow(a, dtype), _borrow(b, dtype)


def ternary(x: ArrayLike, y: ArrayLike, z: ArrayLike) -> tuple[RealArray, RealArray, RealArray]:
    a, b, c = _read(x), _read(y), _read(z)
    dtype = _result_type((a.dtype, b.dtype, c.dtype))
    return _borrow(a, dtype), _borrow(b, dtype), _borrow(c, dtype)
