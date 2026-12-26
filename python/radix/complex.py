"""Complex arrays, elementary functions and compensated linear algebra."""

import numpy as np

from . import core
from ._core import core as _native
from ._expression import Expression, Operators, function as _function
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
                 else core.astype(x, dt, casting="unsafe") if isinstance(x,Expression) else np.asarray(x,dtype=dt) for x in values)


_elementwise = ("add", "subtract", "multiply", "divide", "negate", "conj", "real", "imag",
                "angle", "sqrt", "exp", "exp2", "expm1", "log", "log1p", "log2", "log10",
                "pow", "sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh", "tanh",
                "asinh", "acosh", "atanh", "sincos")
for _op in _elementwise:
    globals()[_op] = _function(_op, complex_domain=True)
abs = _function("magnitude", complex_domain=True)
__all__ = [*_elementwise, "abs", "dot", "vdot", "matmul"]


def dot(x, y, *, device=None, out=None):
    if device is not None or out is not None or _on_gpu() or isinstance(x, Operators) or isinstance(y, Operators):
        from .tensor import _inner
        return _inner(*_operands(x,y), device=device, out=out)
    return _native.complex_dot(*(np.ascontiguousarray(a) for a in _inputs(x, y)), False)


def vdot(x, y, *, device=None, out=None):
    if device is not None or out is not None or _on_gpu() or isinstance(x, Operators) or isinstance(y, Operators):
        from .tensor import _inner
        return _inner(*_operands(x,y), device=device, out=out, conjugate=True)
    return _native.complex_dot(*(a.ravel() for a in _inputs(x, y)), True)


def matmul(x, y, *, device=None, out=None):
    from .tensor import matmul as execute
    return execute(*_operands(x,y), device=device, out=out)
