"""Explicit OpenCL devices, resident arrays and synchronization."""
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


def devices() -> tuple[Device, ...]:
    """Available OpenCL GPUs. Empty on CPU-only builds."""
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

    def numpy(self):
        """Wait for the producing kernel and return an independent host copy."""
        return self._handle.numpy()

    def sum(self, axis=None, *, keepdims=False):
        return core.sum(self, axis, keepdims=keepdims)


def _index(value):
    if value is None:
        return max(0, _native.context()[3])
    index = operator.index(value)
    if index < 0:
        raise ValueError("negative GPU index")
    return index


def asarray(x, *, device=None, dtype=None):
    """Upload to a GPU. No implicit cross-device movement or precision change."""
    if isinstance(x, Array):
        if (device is not None and x.device != _index(device)) or (dtype is not None and x.dtype != np.dtype(dtype)):
            raise ValueError("resident array conversion requires an explicit host copy")
        return x
    a = np.asarray(x)
    if a.dtype.kind not in "biuf":
        raise TypeError("OpenCL requires real data")
    dt = core.result_type(a.dtype) if dtype is None else np.dtype(dtype)
    if dt not in (np.dtype("f4"), np.dtype("f8")):
        raise TypeError("GPU storage must be float32 or float64")
    return Array(_native.upload(_index(device), np.require(a, dtype=dt, requirements=["C", "A"])))


def synchronize(device=None):
    """Wait for all previously submitted work on one device."""
    _native.synchronize(_index(device))
