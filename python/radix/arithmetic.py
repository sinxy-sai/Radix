"""Arbitrary-precision integers, binary fixed point and real elementwise arithmetic."""

from numpy.typing import ArrayLike

from ._arrays import RealArray, binary, ternary, unary
from ._core import arithmetic as _native
from ._expression import Expression, Operators, _apply
from ._core.core import on_gpu as _on_gpu

BigInt = _native.BigInt
FixedPoint = _native.FixedPoint

__all__ = ["BigInt", "FixedPoint", "abs", "trunc", "floor", "ceil", "round",
           "add", "subtract", "multiply", "divide", "fmod", "multiply_add"]


def abs(x: ArrayLike, *, out: RealArray | None = None) -> RealArray | float:
    """Magnitude, with positive zero for either signed zero."""
    if out is not None:
        return _native.abs_into(x, out, unary)
    return _native.abs(x, unary)


def trunc(x: ArrayLike, *, out: RealArray | None = None) -> RealArray | float:
    """Discard fractional bits toward zero."""
    if out is not None:
        return _native.trunc_into(x, out, unary)
    return _native.trunc(x, unary)


def floor(x: ArrayLike, *, out: RealArray | None = None) -> RealArray | float:
    """Largest integer no greater than x, in the input floating format."""
    if out is not None:
        return _native.floor_into(x, out, unary)
    return _native.floor(x, unary)


def ceil(x: ArrayLike, *, out: RealArray | None = None) -> RealArray | float:
    """Smallest integer no less than x, in the input floating format."""
    if out is not None:
        return _native.ceil_into(x, out, unary)
    return _native.ceil(x, unary)


def round(x: ArrayLike, *, out: RealArray | None = None) -> RealArray | float:
    """Round to nearest, with ties away from zero."""
    if out is not None:
        return _native.round_into(x, out, unary)
    return _native.round(x, unary)


def add(x: ArrayLike, y: ArrayLike, *, out: RealArray | None = None, device=None) -> RealArray | float:
    """Elementwise sum."""
    if device is not None or _on_gpu() or isinstance(x, Operators) or isinstance(y, Operators):
        return _apply(Expression("add", x, y), out=out, device=device)
    if out is not None:
        return _native.add_into(x, y, out, binary)
    return _native.add(x, y, binary)


def subtract(x: ArrayLike, y: ArrayLike, *, out: RealArray | None = None, device=None) -> RealArray | float:
    """Subtract y from x."""
    if device is not None or _on_gpu() or isinstance(x, Operators) or isinstance(y, Operators):
        return _apply(Expression("subtract", x, y), out=out, device=device)
    if out is not None:
        return _native.subtract_into(x, y, out, binary)
    return _native.subtract(x, y, binary)


def multiply(x: ArrayLike, y: ArrayLike, *, out: RealArray | None = None, device=None) -> RealArray | float:
    """Elementwise product."""
    if device is not None or _on_gpu() or isinstance(x, Operators) or isinstance(y, Operators):
        return _apply(Expression("multiply", x, y), out=out, device=device)
    if out is not None:
        return _native.multiply_into(x, y, out, binary)
    return _native.multiply(x, y, binary)


def divide(x: ArrayLike, y: ArrayLike, *, out: RealArray | None = None, device=None) -> RealArray | float:
    """Floating division, with IEEE infinities and NaNs at zero."""
    if device is not None or _on_gpu() or isinstance(x, Operators) or isinstance(y, Operators):
        return _apply(Expression("divide", x, y), out=out, device=device)
    if out is not None:
        return _native.divide_into(x, y, out, binary)
    return _native.divide(x, y, binary)


def fmod(x: ArrayLike, y: ArrayLike, *, out: RealArray | None = None) -> RealArray | float:
    """Remainder after truncating the quotient, with the sign of x."""
    if out is not None:
        return _native.fmod_into(x, y, out, binary)
    return _native.fmod(x, y, binary)


def multiply_add(x: ArrayLike, y: ArrayLike, z: ArrayLike, *, out: RealArray | None = None, device=None) -> RealArray | float:
    """Evaluate x*y + z in one pass, rounding the product before addition."""
    if device is not None or _on_gpu() or isinstance(x, Operators) or isinstance(y, Operators) or isinstance(z, Operators):
        return _apply(Expression("multiply", x, y) + z, out=out, device=device)
    return _native.multiply_add_into(x, y, z, out, ternary)
