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
    return _native.abs(x, unary)


def trunc(x: ArrayLike) -> RealArray | float:
    """Discard fractional bits toward zero."""
    return _native.trunc(x, unary)


def floor(x: ArrayLike) -> RealArray | float:
    """Largest integer no greater than x, in the input floating format."""
    return _native.floor(x, unary)


def ceil(x: ArrayLike) -> RealArray | float:
    """Smallest integer no less than x, in the input floating format."""
    return _native.ceil(x, unary)


def round(x: ArrayLike) -> RealArray | float:
    """Round to nearest, with ties away from zero."""
    return _native.round(x, unary)


def add(x: ArrayLike, y: ArrayLike) -> RealArray | float:
    """Elementwise sum."""
    return _native.add(x, y, binary)


def subtract(x: ArrayLike, y: ArrayLike) -> RealArray | float:
    """Subtract y from x."""
    return _native.subtract(x, y, binary)


def multiply(x: ArrayLike, y: ArrayLike) -> RealArray | float:
    """Elementwise product."""
    return _native.multiply(x, y, binary)


def divide(x: ArrayLike, y: ArrayLike) -> RealArray | float:
    """Floating division, with IEEE infinities and NaNs at zero."""
    return _native.divide(x, y, binary)


def fmod(x: ArrayLike, y: ArrayLike) -> RealArray | float:
    """Remainder after truncating the quotient, with the sign of x."""
    return _native.fmod(x, y, binary)
