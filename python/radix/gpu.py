"""Explicit GPU devices, resident arrays and synchronization."""
from typing import NamedTuple
import operator

import numpy as np

from . import core
from ._core import core as _native
from ._expression import Operators


class Device(NamedTuple):
    index: int
    name: str
    vendor: str
    memory_bytes: int
    compute_units: int
    fp64: bool
    accurate_divide: bool
    backend: str


def devices() -> tuple[Device, ...]:
    """Available GPU drivers. A physical GPU can have several entries. Empty on CPU-only builds."""
    return tuple(Device(i, *row) for i, row in enumerate(_native.devices()))


class Array(Operators):
    """Device-resident storage. Arithmetic builds a graph without a host transfer."""
    __slots__ = ("_handle", "device", "shape", "dtype", "nbytes")

    def __init__(self, handle):
        self._handle = handle
        self.device = handle.device
        self.shape = handle.shape
        self.dtype = handle.dtype
        self.nbytes = handle.nbytes

    def reshape(self, shape):
        """Share this contiguous allocation using a new, equal-sized shape."""
        return Array(self._handle.reshape(tuple(map(operator.index,shape))))

    def numpy(self):
        """Wait for the producing kernel and return an independent host copy."""
        return self._handle.numpy()

    def sum(self, axis=None, *, keepdims=False):
        return core.sum(self, axis, keepdims=keepdims)


def _index(value):
    if value is None:
        return max(0, _native.context()[3])
    if isinstance(value, Device):
        return value.index
    index = core._device(value) if isinstance(value, str) else operator.index(value)
    if index < 0:
        raise ValueError("negative GPU index")
    return index


def asarray(x, *, device=None, dtype=None):
    """Upload to a GPU. Resident inputs permit only same-device lossless conversions."""
    if isinstance(x, Array):
        if device is not None and x.device != _index(device):
            raise ValueError("cross-device conversion requires an explicit host copy")
        if dtype is None or x.dtype == np.dtype(dtype):
            return x
        dtype = np.dtype(dtype)
        if dtype not in (np.dtype("f4"), np.dtype("f8"), np.dtype("c8"), np.dtype("c16")):
            raise TypeError("unsupported GPU storage type")
        return Array(_native.gpu_cast(x._handle, dtype))
    a = np.asarray(x)
    if a.dtype.kind not in "biufc":
        raise TypeError("GPU input must be numeric")
    dt = core.result_type(a.dtype) if dtype is None else np.dtype(dtype)
    if dt not in (np.dtype("f4"), np.dtype("f8"), np.dtype("c8"), np.dtype("c16")):
        raise TypeError("unsupported GPU storage type")
    if a.dtype.kind == "c" and dt.kind != "c":
        raise TypeError("GPU upload would discard imaginary components")
    return Array(_native.upload(_index(device), np.require(a, dtype=dt, requirements=["C", "A"])))


def synchronize(device=None):
    """Wait for all previously submitted work on one device."""
    _native.synchronize(_index(device))


class PoolInfo(NamedTuple):
    cached_bytes: int
    limit_bytes: int
    hits: int
    misses: int


def pool_info(device=None):
    """Idle storage and cumulative allocation counters for this driver."""
    return PoolInfo(*_native.gpu_pool_info(_index(device)))


def clear_cache(device=None):
    """Release unused device storage. Live arrays and views remain valid."""
    _native.gpu_clear_cache(_index(device))


def set_cache_limit(nbytes, device=None):
    """Bound idle storage on one device. Zero disables caching."""
    limit = operator.index(nbytes)
    if limit < 0:
        raise ValueError("negative GPU cache limit")
    _native.gpu_set_cache_limit(_index(device), limit)
