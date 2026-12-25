"""Real elementary functions. Angles are in radians."""

from numpy.typing import ArrayLike

from ._arrays import RealArray, binary, unary
from ._core import elementary as _native

__all__ = [
    "sqrt", "exp", "expm1", "exp2", "log", "log1p", "log2", "log10", "pow",
    "sin", "cos", "tan", "asin", "acos", "atan", "atan2",
]


def sqrt(x: ArrayLike) -> RealArray | float:
    """Nonnegative square root. Negative arguments yield NaN."""
    return _native.sqrt(x, unary)


def exp(x: ArrayLike) -> RealArray | float:
    """Natural exponential."""
    return _native.exp(x, unary)


def expm1(x: ArrayLike) -> RealArray | float:
    """exp(x) - 1 with a direct expansion near zero."""
    return _native.expm1(x, unary)


def exp2(x: ArrayLike) -> RealArray | float:
    """Base-two exponential."""
    return _native.exp2(x, unary)


def log(x: ArrayLike) -> RealArray | float:
    """Natural logarithm. Zero gives negative infinity."""
    return _native.log(x, unary)


def log1p(x: ArrayLike) -> RealArray | float:
    """Natural logarithm of 1 + x with a correction near zero."""
    return _native.log1p(x, unary)


def log2(x: ArrayLike) -> RealArray | float:
    """Base-two logarithm."""
    return _native.log2(x, unary)


def log10(x: ArrayLike) -> RealArray | float:
    """Base-ten logarithm."""
    return _native.log10(x, unary)


def sin(x: ArrayLike) -> RealArray | float:
    """Sine of x in radians."""
    return _native.sin(x, unary)


def cos(x: ArrayLike) -> RealArray | float:
    """Cosine of x in radians."""
    return _native.cos(x, unary)


def tan(x: ArrayLike) -> RealArray | float:
    """Tangent of x in radians."""
    return _native.tan(x, unary)


def asin(x: ArrayLike) -> RealArray | float:
    """Principal arcsine in radians on [-1, 1]."""
    return _native.asin(x, unary)


def acos(x: ArrayLike) -> RealArray | float:
    """Principal arccosine in radians on [-1, 1]."""
    return _native.acos(x, unary)


def atan(x: ArrayLike) -> RealArray | float:
    """Principal arctangent in radians."""
    return _native.atan(x, unary)


def pow(x: ArrayLike, y: ArrayLike) -> RealArray | float:
    """Real x raised to y. Negative finite bases require integer exponents."""
    return _native.pow(x, y, binary)


def atan2(y: ArrayLike, x: ArrayLike) -> RealArray | float:
    """Signed angle of (x, y) in radians, taking y first."""
    return _native.atan2(y, x, binary)
