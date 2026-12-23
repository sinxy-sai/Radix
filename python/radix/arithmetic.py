"""Arbitrary-precision integers, binary fixed point and real elementwise arithmetic."""

from numpy.typing import ArrayLike

from ._arrays import RealArray, binary, unary
from ._core import arithmetic as _native

BigInt = _native.BigInt
FixedPoint = _native.FixedPoint

__all__ = ["BigInt", "FixedPoint", "abs", "trunc", "floor", "ceil", "round",
           "add", "subtract", "multiply", "divide", "fmod"]


def abs(x: ArrayLike) -> RealArray | float:
    """Magnitude, with positive zero for either signed zero."""
    return unary(_native.abs, x)


def trunc(x: ArrayLike) -> RealArray | float:
    """Discard fractional bits toward zero."""
    return unary(_native.trunc, x)


def floor(x: ArrayLike) -> RealArray | float:
    """Largest integer no greater than x, in the input floating format."""
    return unary(_native.floor, x)


def ceil(x: ArrayLike) -> RealArray | float:
    """Smallest integer no less than x, in the input floating format."""
    return unary(_native.ceil, x)


def round(x: ArrayLike) -> RealArray | float:
    """Round to nearest, with ties away from zero."""
    return unary(_native.round, x)


def add(x: ArrayLike, y: ArrayLike) -> RealArray | float:
    """Elementwise sum."""
    return binary(_native.add, x, y)


def subtract(x: ArrayLike, y: ArrayLike) -> RealArray | float:
    """Subtract y from x."""
    return binary(_native.subtract, x, y)


def multiply(x: ArrayLike, y: ArrayLike) -> RealArray | float:
    """Elementwise product."""
    return binary(_native.multiply, x, y)


def divide(x: ArrayLike, y: ArrayLike) -> RealArray | float:
    """Floating division, with IEEE infinities and NaNs at zero."""
    return binary(_native.divide, x, y)


def fmod(x: ArrayLike, y: ArrayLike) -> RealArray | float:
    """Remainder after truncating the quotient, with the sign of x."""
    return binary(_native.fmod, x, y)
