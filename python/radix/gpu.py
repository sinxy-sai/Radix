"""Explicit GPU devices, resident arrays and synchronization."""
from typing import NamedTuple
import operator
import math

import numpy as np

from . import core
from ._core import core as _native
from ._expression import Operators, Expression, OPS, MULTI, _evaluate


class Device(NamedTuple):
    index: int
    name: str
    vendor: str
    memory_bytes: int
    compute_units: int
    fp64: bool
    accurate_divide: bool
    backend: str

    def supports(self, operation, dtype=np.float32, **kwargs):
        return supports(operation, dtype, device=self, **kwargs)

    def capabilities(self, dtype=np.float32):
        return capabilities(self, dtype)


class BackendStatus(NamedTuple):
    backend: str
    built: bool
    available: int
    reason: str


def backend_status():
    """Discovery results, including drivers that are unavailable in this build."""
    return tuple(BackendStatus(*row) for row in _native.backend_status())


class Capability(NamedTuple):
    supported: bool
    reason: str
    result: str


_STORAGE = tuple(map(np.dtype, ("?", "i4", "f4", "f8", "c8", "c16")))
_CREATION = ("empty", "zeros", "ones", "full", "asarray")
_REDUCTIONS = ("sum", "prod", "mean", "min", "max", "norm", "all", "any")


def explain(operation, dtype=np.float32, *, device=None, layout="contiguous"):
    """Check a computation dtype and layout without submitting a kernel."""
    try:
        d = devices()[_index(device)]
    except (ValueError, IndexError, TypeError) as exc:
        return Capability(False, f"device unavailable: {exc}", "")
    dt = np.dtype(dtype)
    def no(reason):
        return Capability(False, reason, "")
    if dt not in _STORAGE:
        return no("unsupported device storage")
    if dt in (np.dtype("f8"), np.dtype("c16")) and not d.fp64:
        return no("FP64 unavailable")
    if layout not in ("contiguous", "strided", "broadcast"):
        return no("unsupported layout")
    # Unqualified names refer to the native catalogue. A qualified call
    # must also be legal in the public namespace that will dispatch it.
    namespace, _, op = operation.removeprefix("radix.").rpartition(".")
    if namespace:
        from . import arithmetic, complex as cx, elementary, linalg, tensor
        modules = {"arithmetic": arithmetic, "elementary": elementary, "complex": cx,
                   "linalg": linalg, "tensor": tensor}
        if namespace == "gpu":
            if op not in _CREATION:
                return no("unknown GPU array operation")
        elif namespace == "core":
            if op not in (*_REDUCTIONS, "where"):
                return no("not a device operation in core")
        elif namespace not in modules or op not in modules[namespace].__all__:
            return no("unknown operation in this namespace")
        if dt.kind == "c" and (namespace in ("elementary", "linalg") or
                               namespace == "arithmetic" and op in arithmetic._REAL_KERNELS):
            return no("real inputs required")
        if namespace == "complex" and dt.kind in "fc":
            # The complex frontend promotes real arguments before dispatch.
            dt = np.dtype("c8" if dt in (np.dtype("f4"), np.dtype("c8")) else "c16")
    if op == "abs" and dt.kind == "c":
        op = "magnitude"
    if op == "scalbn":
        op = "ldexp"
    if op in MULTI:
        op = MULTI[op][0]
    if op in _CREATION or op == "copy":
        pass
    elif op in ("all", "any"):
        if dt.kind != "b":
            return no("boolean mask required")
    elif op in ("sum", "mean", "prod", "norm", "min", "max", "dot", "vdot", "matmul", "matvec"):
        if dt.kind not in "fc":
            return no("floating computation required")
        if dt.kind == "c" and op in ("min", "max", "matvec"):
            return no("real inputs required")
    elif op in OPS:
        _, domain, rule = OPS[op]
        if rule == "logical" and dt.kind != "b":
            return no("boolean mask required")
        if domain == "complex" and dt.kind != "c":
            return no("complex inputs required")
        if domain == "real" and dt.kind == "c":
            return no("real inputs required")
        if dt.kind == "i" or dt.kind == "b" and rule not in ("select", "logical", "predicate"):
            return no("specify floating computation dtype after promotion")
        if op == "divide" and dt == np.dtype("f4") and not d.accurate_divide:
            return no("correctly rounded FP32 division unavailable")
        if dt.kind in "fc" and not _native.gpu_supports(d.index, op, dt):
            return no("unsupported computation type")
    else:
        return no("unknown operation")
    location = "host" if op in (*_REDUCTIONS, "dot", "vdot") else "device"
    return Capability(True, "", location)


def supports(operation, dtype=np.float32, *, device=None, layout="contiguous"):
    return explain(operation, dtype, device=device, layout=layout).supported


def capabilities(device=None, dtype=np.float32):
    names = (*OPS, *MULTI, *_REDUCTIONS, "scalbn", "dot", "vdot", "matmul", "matvec",
             *_CREATION, "copy")
    return {name: explain(name, dtype, device=device) for name in names}


def devices() -> tuple[Device, ...]:
    """Available GPU drivers. A physical GPU can have several entries. Empty on CPU-only builds."""
    return tuple(Device(i, *row) for i, row in enumerate(_native.devices()))


def _shape(shape):
    if isinstance(shape, (tuple, list)):
        return tuple(map(operator.index, shape))
    return (operator.index(shape),)


def _strides(shape):
    n, strides = 1, []
    for dim in reversed(shape):
        strides.append(n)
        n *= dim
    return tuple(reversed(strides))


class Array(Operators):
    """A signed-stride view retaining its device allocation, including for empty slices."""
    __slots__ = ("_base", "_shape", "_steps", "_origin", "_writeable")

    def __init__(self, handle):
        self._base = handle
        self._shape = handle.shape
        self._steps = _strides(self.shape)
        self._origin = 0
        self._writeable = True

    @property
    def device(self): return self._base.device
    @property
    def shape(self): return self._shape
    @property
    def dtype(self): return self._base.dtype
    @property
    def ndim(self): return len(self.shape)
    @property
    def size(self): return math.prod(self.shape)
    @property
    def nbytes(self): return self.size * self.dtype.itemsize
    @property
    def strides(self): return tuple(s*self.dtype.itemsize for s in self._steps)
    @property
    def writeable(self): return self._writeable
    @property
    def T(self): return self.transpose()
    @property
    def is_contiguous(self):
        return not self.size or all(n <= 1 or a == b for n,a,b in zip(self.shape,self._steps,_strides(self.shape)))

    def _view(self, shape, steps, origin, writeable=None):
        v = Array(self._base)
        v._shape = tuple(shape)
        v._steps = tuple(steps)
        v._origin = origin if v.size else 0
        v._writeable = self.writeable if writeable is None else writeable
        return v

    def __getitem__(self, key):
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

    def __setitem__(self, key, value):
        dst = self[key]
        src = asarray(value, device=self.device, dtype=self.dtype)
        dst._assign(src.broadcast_to(dst.shape))

    def reshape(self, *shape):
        dims = _shape(shape[0]) if len(shape)==1 else _shape(shape)
        if dims.count(-1)==1:
            known = math.prod(n for n in dims if n!=-1)
            if known > 0:
                dims = tuple(self.size//known if n==-1 else n for n in dims)
        if any(n<0 for n in dims) or math.prod(dims)!=self.size:
            raise core.ShapeError("cannot change device array size")
        if not self.is_contiguous:
            raise core.ShapeError("reshape requires a contiguous view")
        return self._view(dims, _strides(dims), self._origin)

    def transpose(self, *axes):
        if not axes or len(axes)==1 and axes[0] is None:
            axes = tuple(reversed(range(self.ndim)))
        elif len(axes)==1:
            axes = _shape(axes[0])
        order = tuple(i+self.ndim if i<0 else i for i in axes)
        if sorted(order) != list(range(self.ndim)):
            raise core.ShapeError("invalid axis permutation")
        return self._view([self.shape[i] for i in order], [self._steps[i] for i in order], self._origin)

    def broadcast_to(self, shape):
        shape = _shape(shape)
        if core.broadcast_shape(self.shape, shape) != shape:
            raise core.ShapeError("cannot broadcast to requested shape")
        pad = len(shape)-self.ndim
        steps = (0,)*pad + tuple(s if n==m else 0 for s,n,m in zip(self._steps,self.shape,shape[pad:]))
        return self._view(shape, steps, self._origin, False)

    def _assign(self, src):
        core._validate_out(self, src.shape, src.dtype)
        if src.device != self.device:
            raise ValueError("cross-device output")
        if src is self:
            return self
        if src._base is self._base:
            src = src.copy()
        _native.gpu_copy(src._base, self.shape, src._steps, src._origin, self._base, self._steps, self._origin)
        return self

    def copy(self):
        return empty(self.shape, self.dtype, device=self.device)._assign(self)

    def contiguous(self):
        if self.is_contiguous and self._origin==0 and self.nbytes==self._base.nbytes:
            return self
        return self.copy()

    @property
    def _handle(self):
        a = self.contiguous()
        return a._base if a.shape == a._base.shape else a._base.reshape(a.shape)

    def numpy(self):
        """Download a packed copy in logical order."""
        return self._handle.numpy()

    def fill(self, value):
        self[...] = value
        return self

    def sum(self, axis=None, **kw): return core.sum(self, axis, **kw)
    def mean(self, axis=None, **kw): return core.mean(self, axis, **kw)
    def prod(self, axis=None, **kw): return core.prod(self, axis, **kw)
    def min(self, axis=None, **kw): return core.min(self, axis, **kw)
    def max(self, axis=None, **kw): return core.max(self, axis, **kw)
    def norm(self, axis=None, **kw): return core.norm(self, axis, **kw)
    def all(self, axis=None, **kw): return core.all(self, axis, **kw)
    def any(self, axis=None, **kw): return core.any(self, axis, **kw)


def empty(shape, dtype=np.float64, *, device=None):
    dims, dt = _shape(shape), np.dtype(dtype)
    if any(d<0 for d in dims):
        raise core.ShapeError("negative dimensions")
    if dt not in _STORAGE:
        raise TypeError("unsupported GPU storage type")
    return Array(_native.gpu_empty(_index(device), dt, dims))


def full(shape, value, dtype=None, *, device=None):
    if dtype is None:
        inferred = np.asarray(value).dtype
        dtype = inferred if inferred.kind == "b" else core.result_type(inferred)
    return empty(shape, dtype, device=device).fill(value)


def zeros(shape, dtype=np.float64, *, device=None):
    return full(shape, 0, dtype, device=device)


def ones(shape, dtype=np.float64, *, device=None):
    return full(shape, 1, dtype, device=device)


def _coerce(x, device, dtype):
    if dtype not in _STORAGE:
        raise TypeError("unsupported GPU storage type")
    if isinstance(x, Array):
        if x.device != device:
            raise ValueError("cross-device input")
        return x if x.dtype == dtype else Array(_native.gpu_convert(x._handle, dtype))
    return asarray(x, device=device, dtype=dtype)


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
    if isinstance(x, Expression):
        x = _evaluate(x, None, device, True)
    if isinstance(x, Array):
        if device is not None and x.device != _index(device):
            raise ValueError("cross-device conversion requires an explicit host copy")
        if dtype is None or x.dtype == np.dtype(dtype):
            return x
        dtype = np.dtype(dtype)
        if dtype not in _STORAGE:
            raise TypeError("unsupported GPU storage type")
        return Array(_native.gpu_cast(x._handle, dtype))
    a = np.asarray(x)
    if a.dtype.kind not in "biufc":
        raise TypeError("GPU input must be numeric")
    if dtype is None:
        dt = a.dtype if a.dtype in (np.dtype(bool), np.dtype("i4")) else core.result_type(a.dtype)
    else:
        dt = np.dtype(dtype)
    if dt not in _STORAGE:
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
