"""Real elementary functions. Angles are in radians."""

from numpy.typing import ArrayLike

from ._arrays import RealArray, binary, unary
from ._core import elementary as _native

__all__ = [
    "sqrt", "exp", "expm1", "exp2", "log", "log1p", "log2", "log10", "pow",
    "sin", "cos", "tan", "asin", "acos", "atan", "atan2",
]


def sqrt(x: ArrayLike, *, out: RealArray | None = None) -> RealArray | float:
    """Nonnegative square root. Negative arguments yield NaN."""
    if out is not None:
        return _native.sqrt_into(unary(x), out)
    return _native.sqrt(x, unary)


def exp(x: ArrayLike, *, out: RealArray | None = None) -> RealArray | float:
    """Natural exponential."""
    if out is not None:
        return _native.exp_into(unary(x), out)
    return _native.exp(x, unary)


def expm1(x: ArrayLike, *, out: RealArray | None = None) -> RealArray | float:
    """exp(x) - 1 with a direct expansion near zero."""
    if out is not None:
        return _native.expm1_into(unary(x), out)
    return _native.expm1(x, unary)


def exp2(x: ArrayLike, *, out: RealArray | None = None) -> RealArray | float:
    """Base-two exponential."""
    if out is not None:
        return _native.exp2_into(unary(x), out)
    return _native.exp2(x, unary)


def log(x: ArrayLike, *, out: RealArray | None = None) -> RealArray | float:
    """Natural logarithm. Zero gives negative infinity."""
    if out is not None:
        return _native.log_into(unary(x), out)
    return _native.log(x, unary)


def log1p(x: ArrayLike, *, out: RealArray | None = None) -> RealArray | float:
    """Natural logarithm of 1 + x with a correction near zero."""
    if out is not None:
        return _native.log1p_into(unary(x), out)
    return _native.log1p(x, unary)


def log2(x: ArrayLike, *, out: RealArray | None = None) -> RealArray | float:
    """Base-two logarithm."""
    if out is not None:
        return _native.log2_into(unary(x), out)
    return _native.log2(x, unary)


def log10(x: ArrayLike, *, out: RealArray | None = None) -> RealArray | float:
    """Base-ten logarithm."""
    if out is not None:
        return _native.log10_into(unary(x), out)
    return _native.log10(x, unary)


def sin(x: ArrayLike, *, out: RealArray | None = None) -> RealArray | float:
    """Sine of x in radians."""
    if out is not None:
        return _native.sin_into(unary(x), out)
    return _native.sin(x, unary)


def cos(x: ArrayLike, *, out: RealArray | None = None) -> RealArray | float:
    """Cosine of x in radians."""
    if out is not None:
        return _native.cos_into(unary(x), out)
    return _native.cos(x, unary)


def tan(x: ArrayLike, *, out: RealArray | None = None) -> RealArray | float:
    """Tangent of x in radians."""
    if out is not None:
        return _native.tan_into(unary(x), out)
    return _native.tan(x, unary)


def asin(x: ArrayLike, *, out: RealArray | None = None) -> RealArray | float:
    """Principal arcsine in radians on [-1, 1]."""
    if out is not None:
        return _native.asin_into(unary(x), out)
    return _native.asin(x, unary)


def acos(x: ArrayLike, *, out: RealArray | None = None) -> RealArray | float:
    """Principal arccosine in radians on [-1, 1]."""
    if out is not None:
        return _native.acos_into(unary(x), out)
    return _native.acos(x, unary)


def atan(x: ArrayLike, *, out: RealArray | None = None) -> RealArray | float:
    """Principal arctangent in radians."""
    if out is not None:
        return _native.atan_into(unary(x), out)
    return _native.atan(x, unary)


def pow(x: ArrayLike, y: ArrayLike, *, out: RealArray | None = None) -> RealArray | float:
    """Real x raised to y. Negative finite bases require integer exponents."""
    if out is not None:
        return _native.pow_into(*binary(x, y), out)
    return _native.pow(x, y, binary)


def atan2(y: ArrayLike, x: ArrayLike, *, out: RealArray | None = None) -> RealArray | float:
    """Signed angle of (x, y) in radians, taking y first."""
    if out is not None:
        return _native.atan2_into(*binary(y, x), out)
    return _native.atan2(y, x, binary)
