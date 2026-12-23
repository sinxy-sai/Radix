"""Real vector reductions and matrix multiplication."""

from numpy.typing import ArrayLike

from ._arrays import RealArray, pair, real
from ._core import linalg as _native


def sum(x: ArrayLike) -> float:
    """Neumaier compensated sum of a real vector."""
    return _native.sum(real(x, 1))


def dot(a: ArrayLike, b: ArrayLike) -> float:
    """Compensated dot product of two equal-length real vectors."""
    return _native.dot(*pair(a, b, 1))


def norm(x: ArrayLike) -> float:
    """Euclidean norm with scaling before squaring."""
    return _native.norm(real(x, 1))


def matmul(a: ArrayLike, b: ArrayLike) -> RealArray:
    """Multiply (m, k) by (k, n), accumulating each output as a dot product."""
    return _native.matmul(*pair(a, b, 2))
