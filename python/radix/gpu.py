"""Explicit GPU devices, resident arrays and synchronization."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass as _dataclass
from types import EllipsisType
from typing import NamedTuple, SupportsIndex, cast
import operator
import math

import numpy as np
from numpy.typing import ArrayLike, DTypeLike

import radix as _radix
from . import _expression as _expr, core
from ._core import core as _native
from ._planning import Resources as _Resources
from ._types import REGISTER_DTYPES as _REGISTER_DTYPES
from ._types import Axis as _Axis, Input as _Input, Out as _Out, Target as _Target

_Shape = SupportsIndex | tuple[SupportsIndex, ...] | list[SupportsIndex]
_Slice = SupportsIndex | slice | EllipsisType | None
_Key = _Slice | tuple[_Slice, ...]
_Convert = Callable[[_native.DeviceView, np.dtype], _native.DeviceArray]

__all__ = [
    "Device", "Array", "BackendStatus", "Capability", "Statistics", "PoolInfo", "WorkPlan",
    "backend_status", "devices", "capabilities", "explain", "supports", "plan", "statistics",
    "pool_info", "set_cache_limit", "clear_cache", "empty", "zeros", "ones", "full", "asarray",
    "synchronize",
]


@_dataclass(frozen=True, slots=True)
class Device:
    """A device descriptor. The index selects the device within this process."""
    index: int
    name: str
    vendor: str
    memory_bytes: int
    compute_units: int
    fp64: bool
    accurate_divide: bool
    backend: str

    def __index__(self) -> int:
        return self.index

    def supports(self, operation: str, dtype: DTypeLike = np.float32, *, layout: str = "contiguous") -> bool:
        """Check whether this device supports an operation for the given dtype and layout."""
        return supports(operation, dtype, device=self, layout=layout)

    def capabilities(self, dtype: DTypeLike = np.float32) -> dict[str, "Capability"]:
        """Return the operation table for this device and dtype."""
        return capabilities(self, dtype)


class BackendStatus(NamedTuple):
    backend: str
    built: bool
    available: int
    reason: str


def backend_status() -> tuple[BackendStatus, ...]:
    """Discovery results, including drivers that are unavailable in this build."""
    return tuple(BackendStatus(*row) for row in _native.backend_status())


class Capability(NamedTuple):
    supported: bool
    reason: str
    result: str
    implementation: str = ""
    review: str = "none"
    route: str = ""
    buffer_limit: int = 0
    instruction_limit: int = 0
    packing: str = "none"
    readback: str = "none"


class Statistics(NamedTuple):
    launches: int
    static_launches: int
    compilations: int
    synchronizations: int
    copies: int
    read_bytes: int
    written_bytes: int
    host_reviews: int
    replayed: int
    parameter_bytes: int
    cuda_static: bool


def statistics(device: _Target = None) -> Statistics:
    """Cumulative counters. written_bytes includes parameter_bytes. No synchronization."""
    return Statistics(*_native.gpu_statistics(_index(device)))


_CREATION = ("empty", "zeros", "ones", "full", "asarray")


def _complex_domain(namespace: str, op: str) -> bool:
    # Unqualified vdot retains the complex frontend's promotion. The tensor
    # frontend also accepts real inputs without an implicit complex cast.
    return namespace == "complex" or (not namespace and op == "vdot")


def _operation_dtype(namespace: str, op: str, dtype: np.dtype) -> np.dtype:
    if _complex_domain(namespace, op) and dtype.kind in "fc":
        return core.result_type(np.complex64, dtype)
    return dtype


def explain(operation: str, dtype: DTypeLike = np.float32, *, device: _Target = None,
            layout: str = "contiguous") -> Capability:
    """Check a computation dtype and layout without submitting a kernel."""
    try:
        d = devices()[_index(device)]
    except (ValueError, IndexError, TypeError) as exc:
        return Capability(False, f"device unavailable: {exc}", "")
    dt = np.dtype(dtype)
    def no(reason: str) -> Capability:
        return Capability(False, reason, "")
    if dt not in _REGISTER_DTYPES:
        return no("unsupported device storage")
    if layout not in ("contiguous", "strided", "broadcast"):
        return no("unsupported layout")
    # Unqualified names refer to the native catalogue. A qualified call
    # must also be legal in the public namespace that will dispatch it.
    namespace, _, op = operation.removeprefix("radix.").rpartition(".")
    if namespace:
        if namespace == "gpu":
            if op not in _CREATION:
                return no("unknown GPU array operation")
        elif (namespace not in ("arithmetic", "elementary", "complex", "linalg", "tensor") or
              op not in getattr(_radix, namespace).__all__):
            return no("unknown operation in this namespace")
        if dt.kind == "c" and (namespace in ("elementary", "linalg") or
                               namespace == "arithmetic" and op in _expr.FRONTENDS and
                               _expr.FRONTENDS[op][0] == "arithmetic_real"):
            return no("real inputs required")
    if op in _expr.REDUCTIONS + _expr.PRODUCTS:
        try:
            dt, _ = _native.collective_type(op, [dt] * (2 if op in _expr.PRODUCTS else 1),
                                             _complex_domain(namespace, op))
        except TypeError as exc:
            return no(str(exc))
    else:
        dt = _operation_dtype(namespace, op, dt)
    parts = _expr.MULTI.get(op, (op,))
    for part in parts:
        status = Capability(*_native.gpu_capability(d.index, part, dt))
        if not status.supported:
            return no(status.reason)
    route, buffers, instructions = _native.gpu_route(d.index, parts[0], dt, layout == "contiguous")
    if status.implementation == "storage":
        route = "storage"
    readback = {"finalize": "partials", "conditional": "counter"}.get(status.review, "none")
    if readback == "none" and status.result == "host":
        readback = "result"
    return status._replace(route=route, buffer_limit=buffers, instruction_limit=instructions,
                           readback=readback)


class WorkPlan(NamedTuple):
    """Device workspace and readback before any data-dependent precision replay."""
    shape: tuple[int, ...]
    temporary_bytes: int
    read_bytes: int
    groups: int
    staged: bool
    route: str
    algorithm: str
    review: str
    resources: _Resources
    output_location: str


def plan(operation: str, *inputs: Array, out: _Out = None, axis: _Axis = None,
         keepdims: bool = False) -> WorkPlan:
    """Bind the actual collective graph without uploading, allocating or launching."""
    from ._planning import collective as _collective
    namespace, _, name = operation.removeprefix("radix.").rpartition(".")
    if name not in _expr.REDUCTIONS + _expr.PRODUCTS:
        raise ValueError("use tensor.plan for other graphs")
    if len(inputs) != (2 if name in _expr.PRODUCTS else 1):
        raise TypeError("incorrect operand count")
    if not all(isinstance(x, Array) for x in inputs):
        raise TypeError("expected resident operands")
    if name in _expr.PRODUCTS and (axis is not None or keepdims):
        raise TypeError("axis and keepdims apply only to reductions")
    a = inputs[0]
    if namespace == "linalg" and name in _expr.REDUCTIONS and (a.ndim != 1 or axis is not None or keepdims):
        raise core.ShapeError("expected a real vector")
    if namespace == "linalg" and any(x.dtype.kind == "c" for x in inputs):
        raise TypeError("expected real inputs")
    complex_domain = _complex_domain(namespace, name)
    compute, _ = _native.collective_type(name, [x.dtype for x in inputs], complex_domain)
    status = explain(operation, compute, device=a.device)
    if not status.supported:
        raise ValueError(status.reason)
    p = _collective(name, *inputs, axis=axis, keepdims=keepdims, out=out, device=a.device,
                    complex_domain=complex_domain, inspect=True)
    block = p.blocks[-1]
    if name in ("matmul", "matvec", "vecmat"):
        algorithm = "row" if block.rows else "tiled"
    else:
        algorithm = "partials" if block.groups else "reduction"
    if block.route in ("zero", "empty"):
        algorithm = block.route
    staged = bool(p.staged_outputs) or block.staged or (
        name in ("dot", "vdot") and isinstance(out, Array))
    return WorkPlan(p.shape, p.temporary_bytes, p.read_bytes, block.groups, staged,
                    block.route, algorithm, status.review, p.resources, p.output_locations[0])


def supports(operation: str, dtype: DTypeLike = np.float32, *, device: _Target = None,
             layout: str = "contiguous") -> bool:
    """Check support for an operation without allocating arrays or launching kernels."""
    return explain(operation, dtype, device=device, layout=layout).supported


def capabilities(device: _Target = None, dtype: DTypeLike = np.float32) -> dict[str, "Capability"]:
    """Map operation names to support details for one device and dtype."""
    names = (*_expr.OPS, *_expr.MULTI, *_expr.REDUCTIONS, "scalbn", *_expr.PRODUCTS,
             *_CREATION, "copy")
    return {name: explain(name, dtype, device=device) for name in names}


def devices() -> tuple[Device, ...]:
    """Available GPU drivers. A physical GPU can have several entries. Empty on CPU-only builds."""
    return tuple(Device(i, *row) for i, row in enumerate(_native.devices()))


def _shape(shape: _Shape) -> tuple[int, ...]:
    if isinstance(shape, (tuple, list)):
        return tuple(map(operator.index, shape))
    return (operator.index(shape),)


def _dimensions(args: tuple[_Shape | None, ...]) -> tuple[int, ...]:
    # A shape or permutation can be passed as one sequence or as individual
    # dimensions. operator.index enforces scalar indices in the latter case.
    if len(args) == 1 and args[0] is not None:
        return _shape(args[0])
    return tuple(map(operator.index, cast(tuple[SupportsIndex, ...], args)))


class Array(_expr.Operators):
    """A signed-stride view retaining its device allocation, including for empty slices."""
    __slots__ = ("_base", "_native_view")

    def __init__(self, handle: _native.DeviceArray) -> None:
        self._base = handle
        self._native_view = _native.DeviceView(handle)

    @property
    def _steps(self) -> tuple[int, ...]: return self._native_view.steps
    @property
    def _origin(self) -> int: return self._native_view.origin
    @property
    def device(self) -> int: return self._base.device
    @property
    def shape(self) -> tuple[int, ...]: return self._native_view.shape
    @property
    def dtype(self) -> np.dtype: return self._base.dtype
    @property
    def ndim(self) -> int: return len(self.shape)
    @property
    def size(self) -> int: return math.prod(self.shape)
    @property
    def nbytes(self) -> int: return self.size * self.dtype.itemsize
    @property
    def storage_bytes(self) -> int: return self._base.nbytes
    @property
    def strides(self) -> tuple[int, ...]: return tuple(s*self.dtype.itemsize for s in self._steps)
    @property
    def writeable(self) -> bool: return self._native_view.writable
    @property
    def T(self) -> "Array": return self.transpose()
    @property
    def is_contiguous(self) -> bool:
        return not self.size or all(n <= 1 or a == b for n, a, b in
                                    zip(self.shape, self._steps, core._strides(self.shape)))

    def _view(self, shape: Sequence[int], steps: Sequence[int], origin: int,
              writeable: bool | None = None) -> Array:
        v = Array.__new__(Array)
        v._base = self._base
        v._native_view = _native.DeviceView(self._base, shape, steps, origin if math.prod(shape) else 0,
                                            self.writeable and writeable is not False)
        return v

    def __getitem__(self, key: _Key) -> "Array":
        items = key if isinstance(key, tuple) else (key,)
        missing = self.ndim - sum(k is not None and k is not Ellipsis for k in items)
        if missing < 0 or sum(k is Ellipsis for k in items) > 1:
            raise IndexError("invalid number of indices")
        if not any(k is Ellipsis for k in items):
            items += (Ellipsis,)
        indices = [idx for k in items for idx in ((slice(None),)*missing if k is Ellipsis else (k,))]
        origin, axis, shape, steps = self._origin, 0, [], []
        for k in indices:
            if k is None:
                shape.append(1)
                steps.append(0)
                continue
            n, step = self.shape[axis], self._steps[axis]
            axis += 1
            if isinstance(k, slice):
                start, stop, stride = k.indices(n)
                count = len(range(start, stop, stride))
                shape.append(count)
                steps.append(stride*step if count>1 else 0)
            else:
                if isinstance(k, (bool, np.bool_)):
                    raise TypeError("boolean indexing is not a basic slice")
                start = operator.index(k)
                if start < 0:
                    start += n
                if not 0 <= start < n:
                    raise IndexError("index out of range")
            origin += start*step
        return self._view(shape, steps, origin)

    def __setitem__(self, key: _Key, value: _Input) -> None:
        dst = self[key]
        src = asarray(value, device=self.device, dtype=self.dtype)
        dst._assign(src.broadcast_to(dst.shape))

    def reshape(self, *shape: _Shape) -> Array:
        dims = _dimensions(shape)
        if dims.count(-1)==1:
            known = math.prod(n for n in dims if n!=-1)
            if known > 0:
                dims = tuple(self.size//known if n==-1 else n for n in dims)
        if any(n<0 for n in dims) or math.prod(dims)!=self.size:
            raise core.ShapeError("cannot change device array size")
        if not self.is_contiguous:
            raise core.ShapeError("reshape requires a contiguous view")
        return self._view(dims, core._strides(dims), self._origin)

    def transpose(self, *axes: _Shape | None) -> Array:
        if not axes or len(axes) == 1 and axes[0] is None:
            order = tuple(reversed(range(self.ndim)))
        else:
            order = tuple(i + self.ndim if i < 0 else i for i in _dimensions(axes))
        if sorted(order) != list(range(self.ndim)):
            raise core.ShapeError("invalid axis permutation")
        return self._view([self.shape[i] for i in order], [self._steps[i] for i in order], self._origin)

    def broadcast_to(self, shape: _Shape) -> "Array":
        shape = _shape(shape)
        if core.broadcast_shape(self.shape, shape) != shape:
            raise core.ShapeError("cannot broadcast to requested shape")
        pad = len(shape)-self.ndim
        steps = (0,)*pad + tuple(s if n==m else 0 for s,n,m in zip(self._steps,self.shape,shape[pad:]))
        return self._view(shape, steps, self._origin, False)

    def _assign(self, src: Array) -> Array:
        core._validate_out(self, src.shape, src.dtype)
        if src.device != self.device:
            raise ValueError("cross-device output")
        _native.gpu_copy(src._native_view, self._native_view)
        return self

    def copy(self) -> "Array":
        return empty(self.shape, self.dtype, device=self.device)._assign(self)

    def contiguous(self) -> "Array":
        if self.is_contiguous and self._origin==0 and self.nbytes==self._base.nbytes:
            return self
        return self.copy()

    @property
    def _handle(self) -> _native.DeviceArray:
        a = self.contiguous()
        return a._base if a.shape == a._base.shape else a._base.reshape(a.shape)

    def numpy(self) -> np.ndarray:
        """Download a packed copy in logical order."""
        return self._handle.numpy()

    def fill(self, value: _Input) -> "Array":
        self[...] = value
        return self


def empty(shape: _Shape, dtype: DTypeLike = np.float64, *, device: _Target = None) -> Array:
    """Allocate an uninitialized row-major array on the selected GPU."""
    dims, dt = _shape(shape), np.dtype(dtype)
    if any(d<0 for d in dims):
        raise core.ShapeError("negative dimensions")
    if dt not in _REGISTER_DTYPES:
        raise TypeError("unsupported GPU storage type")
    return Array(_native.gpu_empty(_index(device), dt, dims))


def full(shape: _Shape, value: ArrayLike, dtype: DTypeLike | None = None, *, device: _Target = None) -> Array:
    """Allocate a resident array filled with a scalar value."""
    if dtype is None:
        inferred = np.asarray(value).dtype
        dtype = inferred if inferred.kind == "b" else core.result_type(inferred)
    return empty(shape, dtype, device=device).fill(value)


def zeros(shape: _Shape, dtype: DTypeLike = np.float64, *, device: _Target = None) -> Array:
    """Allocate a zero-filled array on the selected GPU."""
    return full(shape, 0, dtype, device=device)


def ones(shape: _Shape, dtype: DTypeLike = np.float64, *, device: _Target = None) -> Array:
    """Allocate an array of ones on the selected GPU."""
    return full(shape, 1, dtype, device=device)


def _convert_view(x: Array, dtype: np.dtype, convert: _Convert) -> Array:
    compact = tuple(_native.compact_shape(x.shape, x.strides))
    src = x if compact == x.shape else x._view(compact, x._steps, x._origin, False)
    value = Array(convert(src._native_view, dtype))
    return value if compact == x.shape else value.broadcast_to(x.shape)


def _coerce(x: _Input, device: int, dtype: np.dtype) -> Array:
    if dtype not in _REGISTER_DTYPES:
        raise TypeError("unsupported GPU storage type")
    if isinstance(x, Array):
        if x.device != device:
            raise ValueError("cross-device input")
        return x if x.dtype == dtype else _convert_view(x, dtype, _native.gpu_convert)
    return asarray(x, device=device, dtype=dtype)


def _index(value: _Target) -> int:
    if value is None:
        return max(0, _native.context()[3])
    index = core._device(value) if isinstance(value, str) else operator.index(value)
    if index < 0:
        raise ValueError("negative GPU index")
    return index


def asarray(x: _Input, *, device: _Target = None, dtype: DTypeLike | None = None) -> Array:
    """Upload to a GPU. Resident inputs permit only same-device lossless conversions."""
    if isinstance(x, _expr.Expression):
        x = _expr._evaluate(x, None, device, True)
    if isinstance(x, Array):
        if device is not None and x.device != _index(device):
            raise ValueError("cross-device conversion requires an explicit host copy")
        if dtype is None or x.dtype == np.dtype(dtype):
            return x
        dtype = np.dtype(dtype)
        if dtype not in _REGISTER_DTYPES:
            raise TypeError("unsupported GPU storage type")
        return _convert_view(x, dtype, _native.gpu_cast)
    a = np.asarray(x)
    if a.dtype.kind not in "biufc":
        raise TypeError("GPU input must be numeric")
    if dtype is None:
        dt = a.dtype if a.dtype in (np.dtype(bool), np.dtype("i4")) else core.result_type(a.dtype)
    else:
        dt = np.dtype(dtype)
    if dt not in _REGISTER_DTYPES:
        raise TypeError("unsupported GPU storage type")
    if a.dtype.kind == "c" and dt.kind != "c":
        raise TypeError("GPU upload would discard imaginary components")
    compact = tuple(_native.compact_shape(a.shape, a.strides))
    src = a if compact == a.shape else a[tuple(slice(n) for n in compact)]
    result = Array(_native.upload(_index(device), np.require(src, dtype=dt, requirements=["C", "A"])))
    return result if compact == a.shape else result.broadcast_to(a.shape)


def synchronize(device: _Target = None) -> None:
    """Wait for all previously submitted work on one device."""
    _native.synchronize(_index(device))


class PoolInfo(NamedTuple):
    cached_bytes: int
    limit_bytes: int
    hits: int
    misses: int


def pool_info(device: _Target = None) -> PoolInfo:
    """Idle storage and cumulative allocation counters for this driver."""
    return PoolInfo(*_native.gpu_pool_info(_index(device)))


def clear_cache(device: _Target = None) -> None:
    """Release unused device storage. Live arrays and views remain valid."""
    _native.gpu_clear_cache(_index(device))


def set_cache_limit(nbytes: SupportsIndex, device: _Target = None) -> None:
    """Bound idle storage on one device. Zero disables caching."""
    limit = operator.index(nbytes)
    if limit < 0:
        raise ValueError("negative GPU cache limit")
    _native.gpu_set_cache_limit(_index(device), limit)
