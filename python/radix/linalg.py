"""Real vector reductions and matrix products without broadcasting."""

from numpy.typing import ArrayLike

from ._arrays import RealArray, _buffer, _read
from .core import _result_type
from ._core.core import on_gpu as _on_gpu
from ._expression import Operators
from ._core import linalg as _native

__all__ = ["sum", "dot", "norm", "matvec", "matmul", "thread_limit", "gemm_backend"]


def gemm_backend() -> str:
    """Best available GEMM kernel. Small or exceptional inputs may use a fallback."""
    return _native.gemm_backend()


def thread_limit() -> int:
    """Return the maximum participants in a parallel operation, including the caller."""
    return _native.thread_limit()


def _vector(x: ArrayLike) -> tuple[RealArray]:
    a = _read(x)
    return (_buffer(a, _result_type((a.dtype,))),)


def _pair(x: ArrayLike, y: ArrayLike) -> tuple[RealArray, RealArray]:
    a, b = _read(x), _read(y)
    dtype = _result_type((a.dtype, b.dtype))
    return _buffer(a, dtype), _buffer(b, dtype)


def _real_operand(x):
    a = x if isinstance(x, Operators) else _read(x)
    if a.dtype.kind not in "biuf":
        raise TypeError("expected real input")
    return a


def _vector_reduce(x, name, device, out):
    from . import core, tensor
    x = _real_operand(x)
    if len(x.shape) != 1:
        raise core.ShapeError("expected a real vector")
    result = getattr(tensor, name)(x, out=out, device=device)
    return float(result) if out is None and not isinstance(result, Operators) else result


def sum(x: ArrayLike, *, device=None, out=None) -> float:
    """Sum a real vector, returning zero for an empty input."""
    if device is not None or out is not None or _on_gpu() or isinstance(x, Operators):
        return _vector_reduce(x, "sum", device, out)
    return _native.sum(x, _vector)


def dot(a: ArrayLike, b: ArrayLike, *, device=None, out=None):
    """Inner product of two vectors of equal length."""
    if device is not None or out is not None or _on_gpu() or isinstance(a, Operators) or isinstance(b, Operators):
        from .tensor import _inner
        result = _inner(_real_operand(a), _real_operand(b), device=device, out=out)
        return float(result) if out is None and not isinstance(result, Operators) else result
    return _native.dot(a, b, _pair)


def norm(x: ArrayLike, *, device=None, out=None) -> float:
    """Euclidean norm of a real vector. Infinity takes precedence over NaN."""
    if device is not None or out is not None or _on_gpu() or isinstance(x, Operators):
        return _vector_reduce(x, "norm", device, out)
    return _native.norm(x, _vector)


def matvec(a: ArrayLike, x: ArrayLike, *, device=None, out=None):
    """Multiply an (m, k) matrix and a length-k vector, returning a length-m vector."""
    if device is not None or out is not None or _on_gpu() or isinstance(a, Operators) or isinstance(x, Operators):
        from .tensor import _inner
        return _inner(_real_operand(a), _real_operand(x), device=device, out=out, matvec=True)
    return _native.matvec(a, x, _pair)


def matmul(a: ArrayLike, b: ArrayLike, *, device=None, out=None) -> RealArray:
    """Multiply two matrices of shapes (m, k) and (k, n), returning shape (m, n)."""
    if device is not None or out is not None or _on_gpu() or isinstance(a, Operators) or isinstance(b, Operators):
        from .tensor import matmul as execute
        return execute(_real_operand(a), _real_operand(b), device=device, out=out)
    return _native.matmul(a, b, _pair)
