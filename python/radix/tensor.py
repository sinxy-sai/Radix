"""Typed expressions, reductions and matrix products on the selected device."""
import builtins
import operator

from ._expression import Expression, evaluate, fuse, lazy, _apply
from ._planning import ExecutionPlan, plan

__all__ = ["ExecutionPlan", "plan", "Expression", "lazy", "evaluate", "fuse", "sum", "mean",
           "prod", "min", "max", "norm", "all", "any", "where", "dot", "vdot", "matvec", "matmul"]


def _collective_plan(expr, out, device):
    # Immediate reductions and inner products return host values by default.
    # Explicit destinations win. Matrix outputs follow the input device.
    return plan(expr, device=device, out=out, _host=expr.op not in ("matvec", "matmul"))


def _collective(name, *inputs, axis=None, keepdims=False, out=None, device=None,
                complex_domain=False, inspect=False):
    axes = (None if axis is None else tuple(map(operator.index, axis))
            if isinstance(axis, tuple) else (operator.index(axis),))
    expr = Expression(name, *inputs, axes=axes, keepdims=keepdims, complex_domain=complex_domain)
    if not inspect and builtins.any(isinstance(x, Expression) for x in inputs):
        return _apply(expr, out=out, device=device)
    bound = _collective_plan(expr, out, device)
    if inspect:
        return bound
    value = bound.execute()
    return expr.dtype.type(value) if out is None and not expr.shape else value


def sum(x, axis=None, *, keepdims=False, out=None, device=None):
    return _collective("sum", x, axis=axis, keepdims=keepdims, out=out, device=device)


def mean(x, axis=None, *, keepdims=False, out=None, device=None):
    return _collective("mean", x, axis=axis, keepdims=keepdims, out=out, device=device)


def prod(x, axis=None, *, keepdims=False, out=None, device=None):
    return _collective("prod", x, axis=axis, keepdims=keepdims, out=out, device=device)


def min(x, axis=None, *, keepdims=False, out=None, device=None):
    return _collective("min", x, axis=axis, keepdims=keepdims, out=out, device=device)


def max(x, axis=None, *, keepdims=False, out=None, device=None):
    return _collective("max", x, axis=axis, keepdims=keepdims, out=out, device=device)


def norm(x, axis=None, *, keepdims=False, out=None, device=None):
    return _collective("norm", x, axis=axis, keepdims=keepdims, out=out, device=device)


def all(x, axis=None, *, keepdims=False, out=None, device=None):
    return _collective("all", x, axis=axis, keepdims=keepdims, out=out, device=device)


def any(x, axis=None, *, keepdims=False, out=None, device=None):
    return _collective("any", x, axis=axis, keepdims=keepdims, out=out, device=device)


def where(condition, x, y, *, out=None, device=None):
    from .arithmetic import where as select
    return select(condition, x, y, out=out, device=device)


def dot(a, b, *, device=None, out=None):
    return _collective("dot", a, b, device=device, out=out)


def vdot(a, b, *, device=None, out=None):
    return _collective("vdot", a, b, device=device, out=out)


def matvec(a, b, *, device=None, out=None):
    return _collective("matvec", a, b, device=device, out=out)


def matmul(a, b, *, device=None, out=None):
    return _collective("matmul", a, b, device=device, out=out)
