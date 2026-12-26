"""Typed expressions, reductions and matrix products on the selected device."""
import math
import builtins
import operator

import numpy as np

from ._core import core as _native, linalg as _linalg
from ._expression import Expression, _evaluate, _resident, evaluate, fuse, lazy
from .core import ShapeError, _device, _result_type, _validate_out, _write

__all__ = ["Expression", "lazy", "evaluate", "fuse", "sum", "mean", "prod", "min", "max", "norm", "all", "any", "where", "matmul"]


def _reduce(x, operation, axis, keepdims, out, device):
    from . import gpu
    axes = None if axis is None else tuple(map(operator.index, axis)) if isinstance(axis, tuple) else (operator.index(axis),)
    target = _device(device)
    if isinstance(out, gpu.Array):
        if device == "cpu" or target >= 0 and target != out.device:
            raise ValueError("output on a different device")
        target = out.device
        device = f"gpu:{target}"
    if isinstance(x, Expression):
        x = _evaluate(x, None, device, keep_on_device=True)
    if isinstance(x, gpu.Array) or target >= 0:
        if device == "cpu":
            raise ValueError("resident input on a different device")
        a = gpu.asarray(x, device=None if target < 0 else target)
        if a.dtype.kind not in "fc":
            a = gpu._coerce(a, a.device, _result_type((a.dtype,)))
        if operation == 0 and not isinstance(out, gpu.Array):
            value = _native.gpu_sum(a._handle, axes, keepdims)
        else:
            result = gpu.Array(_native.gpu_reduce(a._handle, operation, axes, keepdims))
            if isinstance(out, gpu.Array):
                return _write(result, out)
            value = result.numpy()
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
        if operation == 5 and dtype.kind == "c":
            # Reduce real and imaginary components together, so that neither
            # an intermediate modulus nor an unscaled square can overflow.
            parts = np.stack((a.real, a.imag), axis=-1)
            if axes is not None:
                if builtins.any(i < -a.ndim or i >= a.ndim for i in axes):
                    raise ShapeError("axis out of bounds")
                axes = tuple(i % a.ndim for i in axes) + (a.ndim,)
            value = _native.reduce(parts, operation, axes, keepdims)
            if keepdims:
                value = value[..., 0]
        else:
            value = _native.reduce(a, operation, axes, keepdims)
    if out is None and not value.ndim:
        return value[()]
    return _write(value, out)


def sum(x, axis=None, *, keepdims=False, out=None, device=None):
    return _reduce(x, 0, axis, keepdims, out, device)


def mean(x, axis=None, *, keepdims=False, out=None, device=None):
    return _reduce(x, 1, axis, keepdims, out, device)


def prod(x, axis=None, *, keepdims=False, out=None, device=None):
    return _reduce(x, 2, axis, keepdims, out, device)


def min(x, axis=None, *, keepdims=False, out=None, device=None):
    return _reduce(x, 3, axis, keepdims, out, device)


def max(x, axis=None, *, keepdims=False, out=None, device=None):
    return _reduce(x, 4, axis, keepdims, out, device)


def norm(x, axis=None, *, keepdims=False, out=None, device=None):
    return _reduce(x, 5, axis, keepdims, out, device)


def _mask_reduce(x, axis, keepdims, out, device, every):
    from . import gpu
    x = x if isinstance(x, (Expression, gpu.Array)) else np.asarray(x)
    if x.dtype.kind != "b":
        raise TypeError("expected boolean mask")
    target = _device(device)
    if isinstance(out, gpu.Array):
        if device == "cpu" or target >= 0 and target != out.device:
            raise ValueError("output on different device")
        target = out.device
        device = f"gpu:{target}"
    if _resident(x) or target >= 0:
        if device == "cpu":
            raise ValueError("resident input on different device")
        v = _operand(x, device)
        a = gpu.asarray(v, device=None if target < 0 else target)
        axes = None if axis is None else axis if isinstance(axis, tuple) else (operator.index(axis),)
        data = gpu._coerce(a, a.device, np.dtype("f4"))
        # A product of zeros and ones is exact. Invert before and after for any.
        if not every:
            data = (np.float32(1)-data).eval()
        p = gpu.Array(_native.gpu_reduce(data._handle, 2, axes, keepdims))
        if not every:
            p = (np.float32(1)-p).eval()
        value = gpu._coerce(p, p.device, np.dtype(bool))
        if isinstance(out, gpu.Array):
            return _write(value, out)
        value = value.numpy()
    else:
        value = np.asarray((np.all if every else np.any)(_operand(x, device), axis=axis, keepdims=keepdims))
    return value[()] if out is None and not value.ndim else _write(value, out)


def all(x, axis=None, *, keepdims=False, out=None, device=None):
    return _mask_reduce(x, axis, keepdims, out, device, True)


def any(x, axis=None, *, keepdims=False, out=None, device=None):
    return _mask_reduce(x, axis, keepdims, out, device, False)


def where(condition, x, y, *, out=None, device=None):
    from .arithmetic import where as select
    return select(condition, x, y, out=out, device=device)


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


def _inner(a, b, *, device=None, out=None, conjugate=False, matvec=False):
    """Return vector products to the host by default, respecting an explicit destination."""
    from . import gpu, linalg
    resident = _resident(a) or _resident(b)
    target = _product_device((a, b, out), _device(device), device)
    if target >= 0:
        device = f"gpu:{target}"
    a, b = _operand(a, device), _operand(b, device)
    target = _product_device((a, b, out), target, device)
    if conjugate:
        if isinstance(a, gpu.Array):
            a = a.contiguous()
        if isinstance(b, gpu.Array):
            b = b.contiguous()
        a, b = a.reshape((math.prod(a.shape),)), b.reshape((math.prod(b.shape),))
    if len(a.shape) != (2 if matvec else 1) or len(b.shape) != 1 or a.shape[-1] != b.shape[0]:
        raise ShapeError("incorrect vector dimensions")
    dtype = _result_type((a.dtype, b.dtype))
    if out is not None:
        _validate_out(out, (a.shape[0],) if matvec else (), dtype)
    if target >= 0:
        left, right = (gpu.asarray(x, device=target, dtype=dtype) for x in (a, b))
        if matvec:
            column = right.contiguous().reshape((b.shape[0], 1))
            result = matmul(left, column, device=target).reshape((a.shape[0],))
            if not resident and out is None:
                return result.numpy()
            return _write(result, out)
        if conjugate:
            left = _operand(np.conj(left), device)
        value = _native.gpu_dot(left._handle, right._handle)[()]
    elif matvec:
        return _write(_linalg.matvec(a, b, linalg._pair), out)
    elif dtype.kind == "c":
        left, right = (np.ascontiguousarray(x, dtype=dtype) for x in (a, b))
        value = _native.complex_dot(left, right, conjugate)
    else:
        value = _linalg.dot(a, b, linalg._pair)
    return value if out is None else _write(np.asarray(value, dtype=dtype), out)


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
    target = _product_device((*values, out), target, device)
    if target < 0:
        if dtype.kind == "c":
            return _write(_native.complex_matmul(*cx._inputs(a,b)), out)
        return _write(_linalg.matmul(a,b,linalg._pair), out)
    left, right = (gpu.asarray(x, device=target, dtype=dtype) for x in values)
    result = gpu.Array(_native.gpu_matmul(left._handle, right._handle))
    if isinstance(out, gpu.Array):
        return _write(result, out)
    if keep_resident and out is None:
        return result
    return _write(result.numpy(), out)
