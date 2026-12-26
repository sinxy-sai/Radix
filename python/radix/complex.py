"""Complex arrays, elementary functions and compensated linear algebra."""

import numpy as np

from . import core
from ._core import core as _native
from ._expression import Expression, Operators, _apply, _resident
from ._core.core import on_gpu as _on_gpu


def _inputs(*values):
    arrays = tuple(np.asarray(x) for x in values)
    dtype = core.result_type(np.complex64, *(a.dtype for a in arrays))
    return tuple(np.require(x, dtype=dtype, requirements=["A"]) for x in arrays)


def _operands(*args):
    from . import gpu
    if not any(isinstance(x, Operators) for x in args):
        return _inputs(*args)
    values = tuple(x if isinstance(x,Operators) else np.asarray(x) for x in args)
    dt = core.result_type(np.complex64, *(x.dtype for x in values))
    return tuple(gpu.asarray(x,dtype=dt) if isinstance(x,gpu.Array)
                 else x if isinstance(x,Expression) else np.asarray(x,dtype=dt) for x in values)


def _elementwise(name, *args, out=None):
    return _apply(Expression(name, *_operands(*args)),out=out,device=None)


def add(x, y, *, out=None):
    return _elementwise("add", x, y, out=out)


def subtract(x, y, *, out=None):
    return _elementwise("subtract", x, y, out=out)


def multiply(x, y, *, out=None):
    return _elementwise("multiply", x, y, out=out)


def divide(x, y, *, out=None):
    return _elementwise("divide", x, y, out=out)


def conj(x, *, out=None):
    return _elementwise("conj", x, out=out)


def _component(x, phase):
    from . import gpu
    from .tensor import _operand
    resident = _resident(x)
    value = _operand(_operands(x)[0], None)
    if isinstance(value, gpu.Array) or _on_gpu():
        data = gpu.asarray(value, dtype=core.result_type(np.complex64, value.dtype))
        result = gpu.Array(_native.gpu_component(data._handle,phase))
        return result if resident else result.numpy()
    return _native.complex_component(_inputs(value)[0], phase)


def abs(x):
    return _component(x,False)


def angle(x):
    return _component(x,True)


def sqrt(x):
    return _elementwise("sqrt", x)


def exp(x):
    return _elementwise("exp", x)


def log(x):
    return _elementwise("log", x)


def sin(x):
    return _elementwise("sin", x)


def cos(x):
    return _elementwise("cos", x)


def dot(x, y, *, device=None):
    if device is not None or _on_gpu() or isinstance(x, Operators) or isinstance(y, Operators):
        from .tensor import _inner
        return _inner(*_operands(x,y), device=device)
    return _native.complex_dot(*(np.ascontiguousarray(a) for a in _inputs(x, y)), False)


def vdot(x, y, *, device=None):
    if device is not None or _on_gpu() or isinstance(x, Operators) or isinstance(y, Operators):
        from .tensor import _inner
        return _inner(*_operands(x,y), device=device, conjugate=True)
    return _native.complex_dot(*(a.ravel() for a in _inputs(x, y)), True)


def matmul(x, y, *, device=None):
    from .tensor import matmul as execute
    return execute(*_operands(x,y), device=device)
