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
    return unary(_native.sqrt, x)


def exp(x: ArrayLike) -> RealArray | float:
    """Natural exponential."""
    return unary(_native.exp, x)


def expm1(x: ArrayLike) -> RealArray | float:
    """exp(x) - 1 with a direct expansion near zero."""
    return unary(_native.expm1, x)


def exp2(x: ArrayLike) -> RealArray | float:
    """Base-two exponential."""
    return unary(_native.exp2, x)


def log(x: ArrayLike) -> RealArray | float:
    """Natural logarithm. Zero gives negative infinity."""
    return unary(_native.log, x)


def log1p(x: ArrayLike) -> RealArray | float:
    """Natural logarithm of 1 + x with a correction near zero."""
    return unary(_native.log1p, x)


def log2(x: ArrayLike) -> RealArray | float:
    """Base-two logarithm."""
    return unary(_native.log2, x)


def log10(x: ArrayLike) -> RealArray | float:
    """Base-ten logarithm."""
    return unary(_native.log10, x)


def sin(x: ArrayLike) -> RealArray | float:
    """Sine of x in radians."""
    return unary(_native.sin, x)


def cos(x: ArrayLike) -> RealArray | float:
    """Cosine of x in radians."""
    return unary(_native.cos, x)


def tan(x: ArrayLike) -> RealArray | float:
    """Tangent of x in radians."""
    return unary(_native.tan, x)


def asin(x: ArrayLike) -> RealArray | float:
    """Principal arcsine in radians on [-1, 1]."""
    return unary(_native.asin, x)


def acos(x: ArrayLike) -> RealArray | float:
    """Principal arccosine in radians on [-1, 1]."""
    return unary(_native.acos, x)


def atan(x: ArrayLike) -> RealArray | float:
    """Principal arctangent in radians."""
    return unary(_native.atan, x)


def pow(x: ArrayLike, y: ArrayLike) -> RealArray | float:
    """Real x raised to y. Negative finite bases require integer exponents."""
    return binary(_native.pow, x, y)


def atan2(y: ArrayLike, x: ArrayLike) -> RealArray | float:
    """Signed angle of (x, y) in radians, taking y first."""
    return binary(_native.atan2, y, x)
