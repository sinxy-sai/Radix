"""Typed expressions, reductions and matrix products on the selected device."""
import numpy as np

from ._core import tensor as _native
from ._expression import Expression, evaluate, fuse, lazy
from ._planning import ExecutionPlan, collective as _collective, plan as _plan

__all__ = ["ExecutionPlan", "plan", "Expression", "lazy", "evaluate", "fuse", "sum", "mean",
           "prod", "min", "max", "norm", "all", "any", "dot", "vdot", "matvec", "vecmat", "matmul"]


for _public in (Expression, ExecutionPlan, lazy, evaluate, fuse):
    _public.__module__ = __name__


def plan(expr, *, device=None, out=None) -> ExecutionPlan:
    """Compile one or more results for reuse without submitting device work."""
    return _plan(expr, device=device, out=out)


@_native._fast_sum
def sum(x, axis=None, *, keepdims=False, out=None, device=None):
    """Sum over the selected axes. An empty sum is zero."""
    return _collective("sum", x, axis=axis, keepdims=keepdims, out=out, device=device)


@_native._fast_mean
def mean(x, axis=None, *, keepdims=False, out=None, device=None):
    """Arithmetic mean over the selected axes. An empty mean is NaN."""
    return _collective("mean", x, axis=axis, keepdims=keepdims, out=out, device=device)


@_native._fast_prod
def prod(x, axis=None, *, keepdims=False, out=None, device=None):
    """Product over the selected axes. An empty product is one."""
    return _collective("prod", x, axis=axis, keepdims=keepdims, out=out, device=device)


@_native._fast_min
def min(x, axis=None, *, keepdims=False, out=None, device=None):
    """Minimum over nonempty groups, propagating NaN."""
    return _collective("min", x, axis=axis, keepdims=keepdims, out=out, device=device)


@_native._fast_max
def max(x, axis=None, *, keepdims=False, out=None, device=None):
    """Maximum over nonempty groups, propagating NaN."""
    return _collective("max", x, axis=axis, keepdims=keepdims, out=out, device=device)


@_native._fast_norm
def norm(x, axis=None, *, keepdims=False, out=None, device=None):
    """Euclidean norm over real or complex inputs. The output is real."""
    return _collective("norm", x, axis=axis, keepdims=keepdims, out=out, device=device)


def all(x, axis=None, *, keepdims=False, out=None, device=None):
    """True when every element of a mask is true, including an empty group."""
    return _collective("all", x, axis=axis, keepdims=keepdims, out=out, device=device)


def any(x, axis=None, *, keepdims=False, out=None, device=None):
    """True when at least one element of a mask is true."""
    return _collective("any", x, axis=axis, keepdims=keepdims, out=out, device=device)


def _matrix_operator(a, b, *, out=None):
    left_vector = len(a.shape if hasattr(a, "shape") else np.shape(a)) == 1
    right_vector = len(b.shape if hasattr(b, "shape") else np.shape(b)) == 1
    if left_vector:
        fn = dot if right_vector else vecmat
    else:
        fn = matvec if right_vector else matmul
    return fn(a, b, out=out)


@_native._fast_dot
def dot(a, b, *, device=None, out=None):
    """Inner product of equal-length vectors without conjugation."""
    return _collective("dot", a, b, device=device, out=out)


@_native._fast_vdot
def vdot(a, b, *, device=None, out=None):
    """Flatten both arrays in logical order and conjugate the first operand."""
    return _collective("vdot", a, b, device=device, out=out)


@_native._fast_matvec
def matvec(a, b, *, device=None, out=None):
    """Multiply a matrix by a vector."""
    return _collective("matvec", a, b, device=device, out=out)


@_native._fast_vecmat
def vecmat(a, b, *, device=None, out=None):
    """Multiply a row vector by a matrix, without conjugation."""
    return _collective("vecmat", a, b, device=device, out=out)


@_native._fast_matmul
def matmul(a, b, *, device=None, out=None):
    """Multiply two matrices. The inner dimensions must agree."""
    return _collective("matmul", a, b, device=device, out=out)
