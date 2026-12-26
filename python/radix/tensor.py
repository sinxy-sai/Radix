"""Typed expressions, reductions and matrix products on the selected device."""
import math
import operator

import numpy as np

from ._core import core as _native, linalg as _linalg
from ._expression import Expression, _evaluate, _resident, evaluate, fuse, lazy
from .core import ShapeError, _device, _result_type, _validate_out, _write

__all__ = ["Expression", "lazy", "evaluate", "fuse", "sum", "mean", "prod", "min", "max", "norm", "matmul"]


def _reduce(x, operation, axis, keepdims, out, device):
    from . import gpu
    axes = None if axis is None else tuple(map(operator.index, axis)) if isinstance(axis, tuple) else (operator.index(axis),)
    if isinstance(x, Expression):
        x = _evaluate(x, None, device, keep_on_device=True)
    target = _device(device)
    if isinstance(x, gpu.Array) or target >= 0:
        if operation != 0 or device == "cpu":
            raise ValueError("device reduction supports sum; download explicitly for other reductions")
        a = gpu.asarray(x, device=None if target < 0 else target)
        value = _native.gpu_sum(a._handle, axes, keepdims)
    else:
        a = np.asarray(x)
        dtype = _result_type((a.dtype,))
        if a.dtype != dtype or not a.flags.aligned:
            a = np.require(a, dtype=dtype, requirements=["A"])
        # A single contiguous real sum is already a complete vector
        # reduction. Keep the native vector scheduler and scalar output.
        if (operation == 0 and axes is None and not keepdims and out is None
                and a.flags.c_contiguous and dtype.kind == "f"):
            return dtype.type(_linalg.sum(a.ravel()))
        value = _native.reduce(a, operation, axes, keepdims)
    if out is None and not value.ndim:
        return value[()]
    return _write(value, out)


def sum(x, axis=None, *, keepdims=False, out=None, device=None):
    return _reduce(x, 0, axis, keepdims, out, device)


def mean(x, axis=None, *, keepdims=False, out=None):
    return _reduce(x, 1, axis, keepdims, out, None)


def prod(x, axis=None, *, keepdims=False, out=None):
    return _reduce(x, 2, axis, keepdims, out, None)


def min(x, axis=None, *, keepdims=False, out=None):
    return _reduce(x, 3, axis, keepdims, out, None)


def max(x, axis=None, *, keepdims=False, out=None):
    return _reduce(x, 4, axis, keepdims, out, None)


def norm(x, axis=None, *, keepdims=False, out=None):
    return _reduce(x, 5, axis, keepdims, out, None)


def _operand(value, device):
    from . import gpu
    if isinstance(value, Expression):
        return _evaluate(value, None, device, keep_on_device=True)
    return value if isinstance(value, gpu.Array) else np.asarray(value)


def _product_device(values, target, device):
    from . import gpu
    resident = {x.device for x in values if isinstance(x, gpu.Array)}
    if resident:
        if len(resident) > 1 or device == "cpu" or (target >= 0 and target not in resident):
            raise ValueError("product inputs must share a device")
        target = next(iter(resident))
    return target


def _inner(a, b, *, device=None, conjugate=False, matvec=False):
    """Reduce vectors directly to host scalars and retain resident matvec outputs."""
    from . import gpu
    resident = _resident(a) or _resident(b)
    a,b = _operand(a,device), _operand(b,device)
    if conjugate:
        a = _operand(np.conj(a.reshape((math.prod(a.shape),))),device)
        b = b.reshape((math.prod(b.shape),))
    if len(a.shape) != (2 if matvec else 1) or len(b.shape) != 1:
        raise ShapeError("incorrect vector dimensions")
    if not matvec:
        target = _product_device((a, b), _device(device), device)
        if target >= 0:
            dtype = _result_type((a.dtype, b.dtype))
            left, right = (gpu.asarray(x, device=target, dtype=dtype) for x in (a, b))
            return _native.gpu_dot(left._handle, right._handle)[()]
    lhs = a if matvec else a.reshape((1,a.shape[0]))
    result = matmul(lhs,b.reshape((b.shape[0],1)),device=device)
    if isinstance(result,gpu.Array) and (not resident or not matvec):
        result = result.numpy()
    return result.reshape((a.shape[0],)) if matvec else result[0,0]


def matmul(a, b, *, device=None, out=None):
    """Matrix product. A resident operand keeps the result on the same device."""
    from . import gpu, linalg, complex as cx
    target = _device(device)
    keep_resident = _resident(a) or _resident(b)
    values = (_operand(a,device), _operand(b,device))
    a, b = values
    dtype = _result_type((a.dtype,b.dtype))
    if len(a.shape) != 2 or len(b.shape) != 2 or a.shape[1] != b.shape[0]:
        raise ShapeError("matmul requires (m,k) and (k,n)")
    if out is not None:
        _validate_out(out, (a.shape[0],b.shape[1]), dtype)
    target = _product_device(values, target, device)
    if target < 0:
        if dtype.kind == "c":
            return _write(_native.complex_matmul(*cx._inputs(a,b)), out)
        return _write(_linalg.matmul(a,b,linalg._pair), out)
    left, right = (gpu.asarray(x, device=target, dtype=dtype) for x in values)
    result = gpu.Array(_native.gpu_matmul(left._handle, right._handle))
    if keep_resident and out is None:
        return result
    return _write(result.numpy(), out)
