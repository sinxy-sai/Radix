"""Typed expressions, reductions and matrix products on the selected device."""
import math
import builtins
import operator

import numpy as np

from ._core import core as _native, linalg as _linalg
from ._expression import REDUCTIONS, Expression, _apply, _resident, evaluate, fuse, lazy, operand
from ._planning import ExecutionPlan, plan
from .core import ShapeError, _device, _result_type, _validate_out, _write

__all__ = ["ExecutionPlan", "plan", "Expression", "lazy", "evaluate", "fuse", "sum", "mean", "prod", "min", "max", "norm", "all", "any", "where", "dot", "vdot", "matvec", "matmul"]


def _reduce(x, operation, axis, keepdims, out, device):
    from . import gpu
    axes = None if axis is None else tuple(map(operator.index, axis)) if isinstance(axis, tuple) else (operator.index(axis),)
    if isinstance(x, Expression):
        return _apply(Expression(REDUCTIONS[operation], x, axes=axes, keepdims=keepdims), out=out, device=device)
    target = _device(device)
    if isinstance(out, gpu.Array):
        if device == "cpu" or target >= 0 and target != out.device:
            raise ValueError("output on a different device")
        target = out.device
        device = f"gpu:{target}"
    if isinstance(x, gpu.Array) or target >= 0:
        if device == "cpu":
            raise ValueError("resident input on a different device")
        a = gpu.asarray(x, device=None if target < 0 else target)
        if a.dtype.kind not in "fc":
            a = gpu._coerce(a, a.device, _result_type((a.dtype,)))
        if isinstance(out, gpu.Array):
            if not out.writeable:
                raise ValueError("read-only output")
            dtype = np.empty((), dtype=a.dtype).real.dtype if operation == 5 else a.dtype
            if out.dtype != dtype:
                raise TypeError("wrong output dtype")
            _native.gpu_reduce_into(a._native_view, operation, axes, keepdims, out._native_view)
            return out
        if operation == 0:
            value = _native.gpu_sum(a._native_view, axes, keepdims)
        else:
            value = gpu.Array(_native.gpu_reduce(a._native_view, operation, axes, keepdims)).numpy()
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
    if isinstance(x, Expression):
        axes = None if axis is None else tuple(map(operator.index, axis)) if isinstance(axis, tuple) else (operator.index(axis),)
        return _apply(Expression("all" if every else "any", x, axes=axes, keepdims=keepdims), out=out, device=device)
    target = _device(device)
    if isinstance(out, gpu.Array):
        if device == "cpu" or target >= 0 and target != out.device:
            raise ValueError("output on different device")
        target = out.device
        device = f"gpu:{target}"
    if _resident(x) or target >= 0:
        if device == "cpu":
            raise ValueError("resident input on different device")
        a = gpu.asarray(x, device=None if target < 0 else target)
        axes = None if axis is None else axis if isinstance(axis, tuple) else (operator.index(axis),)
        value = gpu.Array(_native.gpu_mask(a._native_view, axes, keepdims, every))
        if isinstance(out, gpu.Array):
            return _write(value, out)
        value = value.numpy()
    else:
        value = np.asarray((np.all if every else np.any)(x, axis=axis, keepdims=keepdims))
    return value[()] if out is None and not value.ndim else _write(value, out)


def all(x, axis=None, *, keepdims=False, out=None, device=None):
    return _mask_reduce(x, axis, keepdims, out, device, True)


def any(x, axis=None, *, keepdims=False, out=None, device=None):
    return _mask_reduce(x, axis, keepdims, out, device, False)


def where(condition, x, y, *, out=None, device=None):
    from .arithmetic import where as select
    return select(condition, x, y, out=out, device=device)


def _product_device(values, target, device):
    from . import gpu
    resident = {x.device for x in values if isinstance(x, gpu.Array)}
    if resident:
        if len(resident) > 1 or device == "cpu" or (target >= 0 and target not in resident):
            raise ValueError("product inputs must share a device")
        target = next(iter(resident))
    return target


def dot(a, b, *, device=None, out=None):
    return _inner(a, b, device=device, out=out)


def vdot(a, b, *, device=None, out=None):
    return _inner(a, b, device=device, out=out, conjugate=True)


def matvec(a, b, *, device=None, out=None):
    return _inner(a, b, device=device, out=out, matvec=True)


def _inner(a, b, *, device=None, out=None, conjugate=False, matvec=False):
    """Return vector products to the host by default, respecting an explicit destination."""
    from . import gpu, linalg
    if isinstance(a, Expression) or isinstance(b, Expression):
        name = "matvec" if matvec else "vdot" if conjugate else "dot"
        return _apply(Expression(name, a, b), out=out, device=device)
    resident = _resident(a) or _resident(b)
    target = _product_device((a, b, out), _device(device), device)
    if target >= 0:
        device = f"gpu:{target}"
    a, b = operand(a), operand(b)
    target = _product_device((a, b, out), target, device)
    if conjugate:
        if math.prod(a.shape) != math.prod(b.shape):
            raise ShapeError("incorrect vector dimensions")
        if target < 0:
            a, b = a.reshape((-1,)), b.reshape((-1,))
    elif len(a.shape) != (2 if matvec else 1) or len(b.shape) != 1 or a.shape[-1] != b.shape[0]:
        raise ShapeError("incorrect vector dimensions")
    dtype = _result_type((a.dtype, b.dtype))
    if matvec and dtype.kind == "c":
        raise TypeError("expected real inputs")
    if out is not None:
        _validate_out(out, (a.shape[0],) if matvec else (), dtype)
    if target >= 0:
        left, right = (gpu.asarray(x, device=target, dtype=dtype) for x in (a, b))
        if matvec:
            if isinstance(out, gpu.Array):
                matmul(left, right[:, None], device=target, out=out[:, None])
                return out
            result = matmul(left, right[:, None], device=target)[:, 0]
            if not resident and out is None:
                return result.numpy()
            return _write(result, out)
        value = _native.gpu_dot(left._native_view, right._native_view, conjugate)[()]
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
    if isinstance(a, Expression) or isinstance(b, Expression):
        return _apply(Expression("matmul", a, b), out=out, device=device)
    target = _device(device)
    keep_resident = _resident(a) or _resident(b)
    values = (operand(a), operand(b))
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
    result = out if isinstance(out, gpu.Array) else gpu.empty((a.shape[0], b.shape[1]), dtype, device=target)
    _native.gpu_matmul(left._native_view, right._native_view, result._native_view)
    if isinstance(out, gpu.Array) or keep_resident and out is None:
        return result
    return _write(result.numpy(), out)
