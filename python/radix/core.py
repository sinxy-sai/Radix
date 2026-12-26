"""Storage and floating-point properties of the native Radix kernels."""

import math
import builtins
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
    from . import arithmetic, elementary
    if name in arithmetic._extra or name in elementary._extra or name == "scalbn":
        return "scalar"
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
    if dt == np.dtype("?") or dt == np.dtype("i4"):
        # Reuse aligned storage; a boolean view needs only the leading bytes.
        words = (count * dt.itemsize + 3) // 4
        memory = _native.zeros_f32(words) if allocate is _native.zeros else _native.empty_f32(words)
        return memory.view(dt)[:count]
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
    if builtins.any(d < 0 for d in dims):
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
    if dtype is None:
        inferred = np.asarray(value).dtype
        dtype = inferred if inferred.kind == "b" else result_type(inferred)
    a = empty(shape, dtype)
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
    physical_cores: int
    numa_nodes: int
    shared_l3_groups: int
    neon: bool
    sve: bool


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
def execution(*, threads: int | None = None, grain: int | None = None, simd: str | None = None,
              device: str | None = None):
    """Scope elementwise SIMD width and worker policy for multidimensional traversal.

    threads=0 uses the process limit. The thread cap also applies to linear
    algebra. A contiguous single block stays serial. Device selection covers
    graph operations, reductions, matrix products and elementary functions.
    GPU inputs and outputs must reside on the selected device.
    """
    previous = _native.context()
    count = previous[0] if threads is None else operator.index(threads)
    minimum = previous[1] if grain is None else operator.index(grain)
    cap = previous[2] if simd is None else ("auto", "avx2", "scalar").index(simd)
    if count < 0 or (grain is not None and minimum <= 0):
        raise ValueError("threads must be nonnegative and grain must be positive")
    _native.set_context(count, minimum, cap, _device(device))
    try:
        yield
    finally:
        _native.set_context(*previous)


class Precision(NamedTuple):
    compute: np.dtype
    accumulator: np.dtype
    digits: int
    needs_product_residual: bool


def precision(dtype):
    """Calculation format, component precision and product residual policy."""
    return Precision(*_native.precision(np.dtype(dtype)))


def can_cast(src, dst):
    """Whether every finite source value can be represented without rounding."""
    a, b = np.dtype(src), np.dtype(dst)
    if (a.kind in "fc" and a.itemsize > (8 if a.kind == "f" else 16)) or (
            b.kind in "fc" and b.itemsize > (8 if b.kind == "f" else 16)):
        raise TypeError("extended precision storage is unsupported")
    return _native.can_cast(a, b)


def astype(x, dtype, *, casting="safe", copy=True):
    """Convert numeric arrays. Narrowing requires explicit authorization."""
    from ._expression import Operators
    from . import gpu
    dst = np.dtype(dtype)
    if isinstance(x, Operators):
        if casting not in ("safe", "same_kind", "unsafe"):
            raise ValueError("invalid casting rule")
        if not can_cast(x.dtype, dst) and (casting == "safe" or not np.can_cast(x.dtype, dst, casting=casting)):
            raise TypeError(f"lossy conversion from {x.dtype} to {dst}")
        if not copy and x.dtype == dst:
            return x
        if isinstance(x, gpu.Array):
            return x.copy() if x.dtype == dst else gpu._coerce(x, x.device, dst)
        return Expression("cast", x, dtype=dst)
    a = np.asarray(x)
    safe = can_cast(a.dtype, dst)
    if casting not in ("safe", "same_kind", "unsafe"):
        raise ValueError("invalid casting rule")
    if casting == "safe" and not safe:
        raise TypeError(f"lossy conversion from {a.dtype} to {dst}")
    if a.dtype == dst and not copy:
        return a
    if (a.dtype != dst and {a.dtype, dst} == {np.dtype("f4"), np.dtype("f8")}
            and a.flags.c_contiguous and a.flags.aligned):
        out = empty(a.shape, dst)
        _native.convert(a, out)
        return out
    return a.astype(dst, casting="unsafe" if safe else casting, copy=copy)


class Schedule(NamedTuple):
    workers: int
    grain: int
    tile: int


def schedule(elements, *, tasks=None, bytes_per_element=16, work="streaming"):
    """Query CPU work partitioning in the current execution scope."""
    kind = ("streaming", "arithmetic", "reduction").index(work)
    return Schedule(*_native.schedule(elements, elements if tasks is None else tasks, bytes_per_element, kind))


def _device(name):
    if name is None:
        return _native.context()[3]
    if not isinstance(name, str):
        from .gpu import Device
        index = name.index if isinstance(name, Device) else operator.index(name)
        if index < 0 or index >= len(_native.devices()):
            raise ValueError("unknown or unavailable device")
        return index
    if name == "cpu":
        return -1
    if isinstance(name, str):
        backend, sep, number = name.partition(":")
        if not sep or number.isdecimal():
            ordinal = int(number or "0")
            available = [i for i, row in enumerate(_native.devices()) if backend in ("gpu", row[-1])]
            if ordinal < len(available):
                return available[ordinal]
    raise ValueError(f"unknown or unavailable device {name}")


def _validate_out(out, shape, dtype):
    from . import gpu
    if isinstance(out, gpu.Array):
        if out.dtype != dtype:
            raise TypeError("wrong output dtype")
        if out.shape != shape:
            raise ShapeError("incorrect output dimensions")
        if not out.writeable:
            raise ValueError("read-only output")
        return
    if not isinstance(out, np.ndarray) or out.dtype != dtype or not out.flags.aligned:
        raise TypeError("expected a naturally aligned output of the computation type")
    if out.shape != shape:
        raise ShapeError("incorrect output dimensions")
    if not out.flags.writeable:
        raise ValueError("read-only output")
    if out.size and not out.flags.c_contiguous:
        width = out.itemsize
        for step, n in sorted((abs(s), n) for s, n in zip(out.strides, out.shape) if n > 1):
            if step < width:
                raise ShapeError("output elements overlap")
            width += (n - 1) * step


def _write(result, out):
    if out is None:
        return result
    from . import gpu
    if isinstance(out, gpu.Array):
        if not isinstance(result, gpu.Array):
            result = np.asarray(result)
            _validate_out(out, result.shape, result.dtype)
            result = gpu.asarray(result, device=out.device, dtype=result.dtype)
        _validate_out(out, result.shape, result.dtype)
        return out._assign(result)
    if isinstance(result, gpu.Array):
        result = result.numpy()
    result = np.asarray(result)
    _validate_out(out, result.shape, result.dtype)
    np.copyto(out, result, casting="no")
    return out


# Existing core imports remain aliases to the tensor implementation.
from .tensor import Expression, evaluate, fuse, lazy, sum, mean, prod, min, max, norm, any, all, where

__all__ += ["Precision", "precision", "can_cast", "astype", "Schedule", "schedule", "Expression",
            "lazy", "evaluate", "fuse", "sum", "mean", "prod", "min", "max", "norm", "any", "all", "where"]
