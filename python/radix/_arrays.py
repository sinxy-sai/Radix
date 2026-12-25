"""Input precision, broadcasting and output shape for real elementwise kernels."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .core import ShapeError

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


def unary(x: ArrayLike) -> RealArray:
    """Normalize only inputs that cannot be borrowed by the binding."""
    a = _read(x)
    return _buffer(a, np.float32 if _single(a) else np.float64)


def binary(x: ArrayLike, y: ArrayLike) -> tuple[RealArray, RealArray]:
    """Preserve scalar broadcasting without materializing a repeated array."""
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
        # The non-singleton carries the output shape. With two
        # singletons the native entry uses the right operand's shape.
        if a.size == b.size == 1:
            b = b.reshape(shape)
    return _buffer(a, dtype), _buffer(b, dtype)


def ternary(x: ArrayLike, y: ArrayLike, z: ArrayLike) -> tuple[tuple[RealArray, ...], tuple[int, ...]]:
    """Normalize three inputs, passing singleton broadcasts as one value."""
    args = (_read(x), _read(y), _read(z))
    dtype = np.float32 if all(_single(a) for a in args) else np.float64
    if args[0].shape == args[1].shape == args[2].shape:
        shape = args[0].shape
    else:
        try:
            shape = np.broadcast_shapes(*(a.shape for a in args))
        except ValueError as exc:
            raise ShapeError(str(exc)) from exc
        args = tuple(a if a.size == 1 else np.broadcast_to(a, shape) for a in args)
        if all(a.size == 1 for a in args):
            args = (*args[:2], args[2].reshape(shape))
    return tuple(_buffer(a, dtype) for a in args), shape
