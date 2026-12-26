"""Complex arrays, elementary functions and compensated linear algebra."""

import numpy as np

from . import core
from ._core import core as _native
from ._expression import FRONTENDS as _frontends, Expression, Operators, _apply, function as _function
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
    return tuple(gpu.asarray(x, dtype=dt) if isinstance(x, gpu.Array) else np.asarray(x, dtype=dt)
                 for x in values)


_elementwise = (*(op for op, (_, cx, _) in _frontends.items() if cx), "sincos")
for _op in _elementwise:
    globals()[_op] = _function(_op, complex_domain=True)
abs = _function("magnitude", complex_domain=True)
__all__ = [*_elementwise, "abs", "dot", "vdot", "matmul"]


def dot(x, y, *, device=None, out=None):
    if isinstance(x, Expression) or isinstance(y, Expression):
        return _apply(Expression("dot", x, y, complex_domain=True), device=device, out=out)
    if device is not None or out is not None or _on_gpu() or isinstance(x, Operators) or isinstance(y, Operators):
        from .tensor import _inner
        return _inner(*_operands(x,y), device=device, out=out)
    return _native.complex_dot(*(np.ascontiguousarray(a) for a in _inputs(x, y)), False)


def vdot(x, y, *, device=None, out=None):
    if isinstance(x, Expression) or isinstance(y, Expression):
        return _apply(Expression("vdot", x, y, complex_domain=True), device=device, out=out)
    if device is not None or out is not None or _on_gpu() or isinstance(x, Operators) or isinstance(y, Operators):
        from .tensor import _inner
        return _inner(*_operands(x,y), device=device, out=out, conjugate=True)
    return _native.complex_dot(*(a.ravel() for a in _inputs(x, y)), True)


def matmul(x, y, *, device=None, out=None):
    if isinstance(x, Expression) or isinstance(y, Expression):
        return _apply(Expression("matmul", x, y, complex_domain=True), device=device, out=out)
    from .tensor import matmul as execute
    return execute(*_operands(x,y), device=device, out=out)
