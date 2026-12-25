"""Storage and floating-point properties of the native Radix kernels."""

import math
import operator
import sys
from contextlib import contextmanager
from functools import lru_cache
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
           "finfo", "constants", "zeros", "empty", "ones", "full", "cpu_profile", "kernel_for",
           "cached_bytes", "clear_cache", "CpuInfo", "cpu_info", "execution", "thread_limit", "broadcast_shape", "result_type"]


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
    return _finfo(np.dtype(dtype))


@lru_cache(maxsize=2)
def _finfo(dtype: np.dtype) -> FloatInfo:
    return FloatInfo(*_native.finfo(dtype))


def constants(dtype: DTypeLike = np.float64) -> Constants:
    """Return Python floats rounded in C++ to the requested real precision."""
    return _constants(np.dtype(dtype))


@lru_cache(maxsize=2)
def _constants(dtype: np.dtype) -> Constants:
    return Constants(*_native.constants(dtype))


def zeros(shape: SupportsIndex | tuple[SupportsIndex, ...],
          dtype: DTypeLike = np.float64) -> np.ndarray:
    """Create a writable C-order array. Nonempty arrays start on an aligned boundary."""
    if type(shape) is int and 0 <= shape <= sys.maxsize:
        if dtype is np.float64 or dtype is float:
            return _native.zeros_f64(shape)
        if dtype is np.float32:
            return _native.zeros_f32(shape)
        if dtype is np.complex64 and shape <= sys.maxsize // 8:
            return _native.zeros_f32(shape * 2).view(dtype)
        if dtype is np.complex128 and shape <= sys.maxsize // 16:
            return _native.zeros_f64(shape * 2).view(dtype)
        return _storage(shape, np.dtype(dtype), _native.zeros)
    return _allocate(shape, dtype, _native.zeros)


def _storage(count, dt, allocate):
    # Native NumPy complex storage consists of interleaved real components.
    # Reinterpret a single aligned allocation, avoiding complex constructors
    # for empty and using the real kernel's bulk zero initialization for zeros.
    if dt.kind == "c" and dt.isnative and dt.itemsize in (8, 16):
        if count > sys.maxsize // dt.itemsize:
            raise SizeOverflowError("complex array exceeds the addressable range")
        if dt.itemsize == 8:
            components = _native.zeros_f32 if allocate is _native.zeros else _native.empty_f32
        else:
            components = _native.zeros_f64 if allocate is _native.zeros else _native.empty_f64
        return components(2 * count).view(dt)
    return allocate(count, dt)


def _allocate(shape, dtype, allocate):
    dims = tuple(map(operator.index, shape)) if isinstance(shape, tuple) else (operator.index(shape),)
    if any(d < 0 for d in dims):
        raise ShapeError("negative dimensions are not allowed")
    dt = np.dtype(dtype)
    count = math.prod(dims)
    # Even for an empty array NumPy must represent strides for the other axes.
    if count > sys.maxsize or (not count and math.prod(d or 1 for d in dims) * dt.itemsize > sys.maxsize):
        raise SizeOverflowError("array shape exceeds the addressable range")
    data = _storage(count, dt, allocate)
    try:
        return data if data.shape == dims else data.reshape(dims)
    except ValueError as exc:
        raise ShapeError(str(exc)) from exc


def empty(shape: SupportsIndex | tuple[SupportsIndex, ...], dtype: DTypeLike = np.float64) -> np.ndarray:
    """Aligned storage for a result that will be fully overwritten."""
    if type(shape) is int and 0 <= shape <= sys.maxsize:
        if dtype is np.float64 or dtype is float:
            return _native.empty_f64(shape)
        if dtype is np.float32:
            return _native.empty_f32(shape)
        if dtype is np.complex64 and shape <= sys.maxsize // 8:
            return _native.empty_f32(shape * 2).view(dtype)
        if dtype is np.complex128 and shape <= sys.maxsize // 16:
            return _native.empty_f64(shape * 2).view(dtype)
        return _storage(shape, np.dtype(dtype), _native.empty)
    return _allocate(shape, dtype, _native.empty)


def full(shape: SupportsIndex | tuple[SupportsIndex, ...], value, dtype: DTypeLike | None = None) -> np.ndarray:
    """Aligned array filled with a scalar, promoted to a supported storage type."""
    a = empty(shape, result_type(np.asarray(value).dtype) if dtype is None else dtype)
    a.fill(value)
    return a


def ones(shape: SupportsIndex | tuple[SupportsIndex, ...], dtype: DTypeLike = np.float64) -> np.ndarray:
    return full(shape, 1, dtype)


def result_type(*dtypes: DTypeLike) -> np.dtype:
    """Return the computation type for a set of numeric input dtypes."""
    return _result_type(tuple(map(np.dtype, dtypes)))


@lru_cache(maxsize=64)
def _result_type(types: tuple[np.dtype, ...]) -> np.dtype:
    return _native.result_type(types)


def broadcast_shape(*shapes: tuple[int, ...]) -> tuple[int, ...]:
    """Trailing-axis broadcast shape, with no allocation of array data."""
    return _broadcast_shape(tuple(tuple(map(operator.index, shape)) for shape in shapes))


@lru_cache(maxsize=64)
def _broadcast_shape(dims: tuple[tuple[int, ...], ...]) -> tuple[int, ...]:
    for shape in dims:
        for n in shape:
            if n < 0:
                raise ShapeError("negative dimension")
            if n > sys.maxsize:
                raise SizeOverflowError("array dimension exceeds the addressable range")
    return tuple(_native.broadcast_shape(dims))


class CpuInfo(NamedTuple):
    logical_threads: int
    l1_data_bytes: int
    l2_bytes: int
    l3_bytes: int
    avx2: bool
    fma: bool
    avx512: bool
    vnni: bool


def cpu_info() -> CpuInfo:
    """Enabled CPU capabilities. Cache sizes are zero when unknown."""
    return CpuInfo(*_native.cpu_info())


def cached_bytes() -> int:
    """Unused native pool storage on the calling thread (shared on MinGW)."""
    return _native.cached_bytes()


def clear_cache() -> None:
    """Return unused pool storage without invalidating any live view."""
    _native.clear_cache()


def thread_limit() -> int:
    return _native.thread_limit()


@contextmanager
def execution(*, threads: int | None = None, grain: int | None = None, simd: str | None = None):
    """Scope elementwise SIMD width and worker policy for multidimensional traversal.

    threads=0 uses the process limit. The thread cap also applies to linear
    algebra. A contiguous single block stays serial.
    Scalar math and linear algebra keep their own ISA policy.
    """
    previous = _native.context()
    count = previous[0] if threads is None else operator.index(threads)
    minimum = previous[1] if grain is None else operator.index(grain)
    cap = previous[2] if simd is None else ("auto", "avx2", "scalar").index(simd)
    if count < 0 or minimum <= 0:
        raise ValueError("threads must be nonnegative and grain must be positive")
    _native.set_context(count, minimum, cap)
    try:
        yield
    finally:
        _native.set_context(*previous)
