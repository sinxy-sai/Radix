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


def sum(x: ArrayLike) -> float:
    """Sum a real vector, returning zero for an empty input."""
    return _native.sum(x, _vector)


def dot(a: ArrayLike, b: ArrayLike, *, device=None) -> float:
    """Inner product of two vectors of equal length."""
    if device is not None or _on_gpu() or isinstance(a, Operators) or isinstance(b, Operators):
        from .tensor import _inner
        return _inner(a, b, device=device)
    return _native.dot(a, b, _pair)


def norm(x: ArrayLike) -> float:
    """Euclidean norm of a real vector. Infinity takes precedence over NaN."""
    return _native.norm(x, _vector)


def matvec(a: ArrayLike, x: ArrayLike, *, device=None) -> RealArray:
    """Multiply an (m, k) matrix and a length-k vector, returning a length-m vector."""
    if device is not None or _on_gpu() or isinstance(a, Operators) or isinstance(x, Operators):
        from .tensor import _inner
        return _inner(a, x, device=device, matvec=True)
    return _native.matvec(a, x, _pair)


def matmul(a: ArrayLike, b: ArrayLike, *, device=None) -> RealArray:
    """Multiply two matrices of shapes (m, k) and (k, n), returning shape (m, n)."""
    if device is not None or _on_gpu() or isinstance(a, Operators) or isinstance(b, Operators):
        from .tensor import matmul as execute
        return execute(a, b, device=device)
    return _native.matmul(a, b, _pair)
