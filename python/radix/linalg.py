"""Real vector reductions, matrix products, factorizations and linear systems.

Vector reductions and dot return a Python float for immediate host results.
Pass a zero-dimensional array as out to retain the storage dtype. Operations
on lazy inputs return expressions until evaluated or bound to an output.
"""

import numpy as np
from numpy.typing import ArrayLike

from . import core
from ._arrays import RealArray, _buffer, _read
from ._expression import Operators as _Operators
from ._core import linalg as _native

LinAlgError = _native.LinAlgError
LinAlgError.__module__ = __name__
LinAlgError.__doc__ = "A numerical factorization or linear system could not be completed."

__all__ = [
    "sum", "mean", "dot", "norm", "matvec", "vecmat", "matmul", "gemm_backend",
    "LinAlgError", "LUFactor", "lu_factor", "solve", "inv", "det", "slogdet", "cholesky",
    "qr", "eigh", "eigvalsh", "svd", "svdvals", "matrix_rank", "pinv", "lstsq",
]


def gemm_backend() -> str:
    """Best GEMM kernel in the current scope. Small or exceptional inputs may use a fallback."""
    return _native.gemm_backend()


_Operand = ArrayLike | _Operators
_ArrayResult = RealArray | _Operators
_ScalarResult = float | _ArrayResult


def _real_operand(x):
    a = x if isinstance(x, _Operators) else _read(x)
    if a.dtype.kind not in "biuf":
        raise TypeError("expected real input")
    return a


def _vector_reduce(x, name, device, out):
    from . import tensor
    x = _real_operand(x)
    if len(x.shape) != 1:
        raise core.ShapeError("expected a real vector")
    result = getattr(tensor, name)(x, out=out, device=device)
    return float(result) if out is None and not isinstance(result, _Operators) else result


@_native._fast_sum
def sum(x: _Operand, *, device=None, out=None) -> _ScalarResult:
    """Sum a real vector, returning zero for an empty input."""
    return _vector_reduce(x, "sum", device, out)


@_native._fast_mean
def mean(x: _Operand, *, device=None, out=None) -> _ScalarResult:
    """Arithmetic mean of a real vector. An empty vector gives NaN."""
    return _vector_reduce(x, "mean", device, out)


@_native._fast_dot
def dot(a: _Operand, b: _Operand, *, device=None, out=None) -> _ScalarResult:
    """Inner product of two vectors of equal length."""
    from .tensor import dot as execute
    result = execute(_real_operand(a), _real_operand(b), device=device, out=out)
    return float(result) if out is None and not isinstance(result, _Operators) else result


@_native._fast_norm
def norm(x: _Operand, *, device=None, out=None) -> _ScalarResult:
    """Euclidean norm of a real vector. Infinity takes precedence over NaN."""
    return _vector_reduce(x, "norm", device, out)


@_native._fast_matvec
def matvec(a: _Operand, x: _Operand, *, device=None, out=None) -> _ArrayResult:
    """Multiply an (m, k) matrix and a length-k vector, returning a length-m vector."""
    from .tensor import matvec as execute
    return execute(_real_operand(a), _real_operand(x), device=device, out=out)


@_native._fast_vecmat
def vecmat(x: _Operand, a: _Operand, *, device=None, out=None) -> _ArrayResult:
    """Multiply a length-k row vector and a (k, n) matrix, returning a length-n vector."""
    from .tensor import vecmat as execute
    return execute(_real_operand(x), _real_operand(a), device=device, out=out)


@_native._fast_matmul
def matmul(a: _Operand, b: _Operand, *, device=None, out=None) -> _ArrayResult:
    """Multiply two matrices of shapes (m, k) and (k, n), returning shape (m, n)."""
    from .tensor import matmul as execute
    return execute(_real_operand(a), _real_operand(b), device=device, out=out)


def _host(a: ArrayLike, dtype=None) -> RealArray:
    if isinstance(a, _Operators) or core._device(None) >= 0:
        raise TypeError("matrix factorization requires host arrays and CPU execution")
    x = _read(a)
    types = (x.dtype,) if dtype is None else (dtype, x.dtype)
    return _buffer(x, core._result_type(types))


class LUFactor:
    """A reusable, independent factorization of a square real matrix.

    Partial pivoting and substitution use binary64. The factors satisfy
    ``a[f.permutation] == f.lower @ f.upper`` up to rounding. The three
    arrays are copies, so callers can modify them without changing a solve.
    """

    __slots__ = ("_factor", "_dtype")

    def __init__(self, a: ArrayLike):
        x = _host(a)
        self._factor = _native.lu_factor(x)
        self._dtype = x.dtype

    @property
    def dtype(self) -> np.dtype:
        """Result dtype for an inverse or a solve with matching inputs."""
        return self._dtype

    @property
    def size(self) -> int:
        """Number of equations."""
        return self._factor.size

    @property
    def singular(self) -> bool:
        """Whether factorization or exact verification identified a singular matrix."""
        return self._factor.singular

    @property
    def permutation(self) -> np.ndarray:
        """Zero-based indices of the permuted rows."""
        return self._factor.permutation

    @property
    def lower(self) -> RealArray:
        """Unit lower triangular factor in binary64."""
        return self._factor.lower

    @property
    def upper(self) -> RealArray:
        """Upper triangular factor in binary64."""
        return self._factor.upper

    def solve(self, b: ArrayLike) -> RealArray:
        """Solve for a vector or multiple right-hand sides in columns."""
        return self._factor.solve(_host(b, self.dtype))

    def inv(self) -> RealArray:
        """Return the inverse using the stored factorization."""
        return self._factor.inv(self.dtype == np.float32)

    def det(self) -> float:
        """Return the determinant, including zero for a singular factor."""
        return self._factor.det()

    def slogdet(self) -> tuple[int, float]:
        """Return the sign and natural logarithm of the determinant magnitude."""
        return self._factor.slogdet()


def lu_factor(a: ArrayLike) -> LUFactor:
    """Factor a finite square matrix once for any number of host solves."""
    return LUFactor(a)


@_native._fast_solve
def solve(a: ArrayLike, b: ArrayLike) -> RealArray:
    """Solve A x = b on the CPU for b of shape (n,) or (n, k)."""
    return LUFactor(a).solve(b)


@_native._fast_inv
def inv(a: ArrayLike) -> RealArray:
    """Inverse of a finite, nonsingular square matrix on the CPU."""
    return LUFactor(a).inv()


@_native._fast_det
def det(a: ArrayLike) -> float:
    """Determinant of a finite square matrix, accumulated with a separate exponent."""
    return LUFactor(a).det()


@_native._fast_slogdet
def slogdet(a: ArrayLike) -> tuple[int, float]:
    """Sign and log absolute determinant. Singular matrices give (0, -inf)."""
    return LUFactor(a).slogdet()


@_native._fast_cholesky
def cholesky(a: ArrayLike) -> RealArray:
    """Return lower triangular L for a finite symmetric positive definite A = L @ L.T."""
    return _native.cholesky(_host(a))


def qr(a: ArrayLike) -> tuple[RealArray, RealArray]:
    """Reduced QR of a finite real matrix on the CPU.

    If a has shape (m, n), Q has shape (m, k) and R has shape (k, n)
    for k = min(m, n). The columns of Q are orthonormal.
    """
    return _native.qr(_host(a))


def eigh(a: ArrayLike) -> tuple[RealArray, RealArray]:
    """Return ascending eigenvalues and orthonormal eigenvector columns.

    The CPU input must be a finite real square matrix with matching triangles.
    """
    return _native.eigh(_host(a))


def eigvalsh(a: ArrayLike) -> RealArray:
    """Return ascending eigenvalues of a finite real symmetric CPU matrix."""
    return _native.eigvalsh(_host(a))


def svd(a: ArrayLike) -> tuple[RealArray, RealArray, RealArray]:
    """Reduced SVD on the CPU. Returns U, s and Vt with (U * s) @ Vt equal to a.

    The singular values are nonnegative and sorted in descending order.
    """
    return _native.svd(_host(a))


def svdvals(a: ArrayLike) -> RealArray:
    """Return singular values in descending order without forming singular vectors."""
    return _native.svdvals(_host(a))


def matrix_rank(a: ArrayLike, *, rcond: float | None = None) -> int:
    """Count singular values strictly above rcond times the largest.

    The default rcond is max(a.shape) times the machine epsilon for a.
    """
    return _native.matrix_rank(_host(a), rcond)


def pinv(a: ArrayLike, *, rcond: float | None = None) -> RealArray:
    """Moore-Penrose inverse on the CPU using the cutoff from matrix_rank."""
    return _native.pinv(_host(a), rcond)


def lstsq(a: ArrayLike, b: ArrayLike, *, rcond: float | None = None
          ) -> tuple[RealArray, RealArray, int, RealArray]:
    """Return the minimum-norm least squares solution, residuals, rank and singular values.

    The input b may be a vector or a matrix of columns. Residuals are one
    squared norm per column when a has full column rank and more rows than
    columns, and an empty array otherwise. The cutoff follows matrix_rank.
    """
    left = _host(a)
    right = _host(b, left.dtype)
    return _native.lstsq(_buffer(left, right.dtype), right, rcond)
