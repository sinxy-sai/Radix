"""Real vector reductions and matrix products without broadcasting."""

import numpy as np
from numpy.typing import ArrayLike

from ._arrays import RealArray, _buffer, _read, _single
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
    return (_buffer(a, np.float32 if _single(a) else np.float64),)


def _pair(x: ArrayLike, y: ArrayLike) -> tuple[RealArray, RealArray]:
    a, b = _read(x), _read(y)
    dtype = np.float32 if _single(a) and _single(b) else np.float64
    return _buffer(a, dtype), _buffer(b, dtype)


def sum(x: ArrayLike) -> float:
    """Sum a real vector, returning zero for an empty input."""
    return _native.sum(x, _vector)


def dot(a: ArrayLike, b: ArrayLike) -> float:
    """Inner product of two vectors of equal length."""
    return _native.dot(a, b, _pair)


def norm(x: ArrayLike) -> float:
    """Euclidean norm of a real vector. Infinity takes precedence over NaN."""
    return _native.norm(x, _vector)


def matvec(a: ArrayLike, x: ArrayLike) -> RealArray:
    """Multiply an (m, k) matrix and a length-k vector, returning a length-m vector."""
    return _native.matvec(a, x, _pair)


def matmul(a: ArrayLike, b: ArrayLike) -> RealArray:
    """Multiply two matrices of shapes (m, k) and (k, n), returning shape (m, n)."""
    return _native.matmul(a, b, _pair)
