"""Storage and floating-point properties of the native Radix kernels."""

import math
import operator
import sys
from typing import NamedTuple, SupportsIndex

import numpy as np
from numpy.typing import DTypeLike

from ._core import core as _native

ShapeError = _native.ShapeError
SizeOverflowError = _native.SizeOverflowError
alignment: int = _native.alignment
backend: str = _native.backend
cpu_profile: str = _native.cpu_profile
fma_enabled: bool = _native.fma_enabled

__all__ = ["ShapeError", "SizeOverflowError", "alignment", "backend", "fma_enabled", "FloatInfo", "Constants",
           "finfo", "constants", "zeros", "cpu_profile", "kernel_for"]


def kernel_for(name: str, dtype: DTypeLike, size: SupportsIndex, *, broadcast: bool = False) -> str:
    """Planned kernel for disjoint contiguous arrays, before tail and exceptional lane repairs."""
    dt = np.dtype(dtype)
    if dt not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise TypeError("kernel_for requires float32 or float64")
    count = operator.index(size)
    if count < 0:
        raise ValueError("negative array length")
    return _native.kernel_for(name, dt.itemsize * 8, count, broadcast)


class FloatInfo(NamedTuple):
    """Native format limits. digits includes the implicit leading bit."""

    dtype: np.dtype
    bits: int
    digits: int
    eps: float
    tiny: float
    smallest_subnormal: float
    max: float
    accumulator_dtype: np.dtype


class Constants(NamedTuple):
    pi: float
    tau: float
    e: float
    ln2: float
    sqrt2: float


def finfo(dtype: DTypeLike = np.float64) -> FloatInfo:
    """Return the real format and accumulation policy used by Radix."""
    return FloatInfo(*_native.finfo(np.dtype(dtype)))


def constants(dtype: DTypeLike = np.float64) -> Constants:
    """Return Python floats rounded in C++ to the requested real precision."""
    return Constants(*_native.constants(np.dtype(dtype)))


def zeros(shape: SupportsIndex | tuple[SupportsIndex, ...],
          dtype: DTypeLike = np.float64) -> np.ndarray:
    """Create a writable C-order array. Nonempty arrays start on an aligned boundary."""
    if type(shape) is int and 0 <= shape <= sys.maxsize:
        if dtype is np.float64 or dtype is float:
            return _native.zeros_f64(shape)
        if dtype is np.float32:
            return _native.zeros_f32(shape)
        return _native.zeros(shape, np.dtype(dtype))
    dims = tuple(map(operator.index, shape)) if isinstance(shape, tuple) else (operator.index(shape),)
    if any(d < 0 for d in dims):
        raise ShapeError("negative dimensions are not allowed")
    dt = np.dtype(dtype)
    count = math.prod(dims)
    # Even for an empty array NumPy must represent strides for the other axes.
    if count > sys.maxsize or (not count and math.prod(d or 1 for d in dims) * dt.itemsize > sys.maxsize):
        raise SizeOverflowError("array shape exceeds the addressable range")
    data = _native.zeros(count, dt)
    try:
        return data if data.shape == dims else data.reshape(dims)
    except ValueError as exc:
        raise ShapeError(str(exc)) from exc
