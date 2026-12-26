"""Arbitrary-precision integers, binary fixed point and real elementwise arithmetic."""

from numpy.typing import ArrayLike

from ._arrays import RealArray, binary, ternary, unary
from ._core import arithmetic as _native
from ._expression import Operators, _real, function as _function
from ._core.core import on_gpu as _on_gpu

BigInt = _native.BigInt
FixedPoint = _native.FixedPoint

__all__ = ["BigInt", "FixedPoint", "abs", "trunc", "floor", "ceil", "round",
           "add", "subtract", "multiply", "divide", "fmod", "multiply_add"]


@_native._fast_abs
def abs(x: ArrayLike, *, out: RealArray | None = None, device=None) -> RealArray | float:
    """Magnitude, with positive zero for either signed zero."""
    if device is not None or isinstance(out, Operators) or _on_gpu() or isinstance(x, Operators):
        return _real("abs", x, out=out, device=device)
    if out is not None:
        return _native.abs_into(x, out, unary)
    return _native.abs(x, unary)


@_native._fast_trunc
def trunc(x: ArrayLike, *, out: RealArray | None = None, device=None) -> RealArray | float:
    """Discard fractional bits toward zero."""
    if device is not None or isinstance(out, Operators) or _on_gpu() or isinstance(x, Operators):
        return _real("trunc", x, out=out, device=device)
    if out is not None:
        return _native.trunc_into(x, out, unary)
    return _native.trunc(x, unary)


@_native._fast_floor
def floor(x: ArrayLike, *, out: RealArray | None = None, device=None) -> RealArray | float:
    """Largest integer no greater than x, in the input floating format."""
    if device is not None or isinstance(out, Operators) or _on_gpu() or isinstance(x, Operators):
        return _real("floor", x, out=out, device=device)
    if out is not None:
        return _native.floor_into(x, out, unary)
    return _native.floor(x, unary)


@_native._fast_ceil
def ceil(x: ArrayLike, *, out: RealArray | None = None, device=None) -> RealArray | float:
    """Smallest integer no less than x, in the input floating format."""
    if device is not None or isinstance(out, Operators) or _on_gpu() or isinstance(x, Operators):
        return _real("ceil", x, out=out, device=device)
    if out is not None:
        return _native.ceil_into(x, out, unary)
    return _native.ceil(x, unary)


@_native._fast_round
def round(x: ArrayLike, *, out: RealArray | None = None, device=None) -> RealArray | float:
    """Round to nearest, with ties away from zero."""
    if device is not None or isinstance(out, Operators) or _on_gpu() or isinstance(x, Operators):
        return _real("round", x, out=out, device=device)
    if out is not None:
        return _native.round_into(x, out, unary)
    return _native.round(x, unary)


@_native._fast_add
def add(x: ArrayLike, y: ArrayLike, *, out: RealArray | None = None, device=None) -> RealArray | float:
    """Elementwise sum."""
    if device is not None or isinstance(out, Operators) or _on_gpu() or isinstance(x, Operators) or isinstance(y, Operators):
        return _real("add", x, y, out=out, device=device)
    if out is not None:
        return _native.add_into(x, y, out, binary)
    return _native.add(x, y, binary)


@_native._fast_subtract
def subtract(x: ArrayLike, y: ArrayLike, *, out: RealArray | None = None, device=None) -> RealArray | float:
    """Subtract y from x."""
    if device is not None or isinstance(out, Operators) or _on_gpu() or isinstance(x, Operators) or isinstance(y, Operators):
        return _real("subtract", x, y, out=out, device=device)
    if out is not None:
        return _native.subtract_into(x, y, out, binary)
    return _native.subtract(x, y, binary)


@_native._fast_multiply
def multiply(x: ArrayLike, y: ArrayLike, *, out: RealArray | None = None, device=None) -> RealArray | float:
    """Elementwise product."""
    if device is not None or isinstance(out, Operators) or _on_gpu() or isinstance(x, Operators) or isinstance(y, Operators):
        return _real("multiply", x, y, out=out, device=device)
    if out is not None:
        return _native.multiply_into(x, y, out, binary)
    return _native.multiply(x, y, binary)


@_native._fast_divide
def divide(x: ArrayLike, y: ArrayLike, *, out: RealArray | None = None, device=None) -> RealArray | float:
    """Floating division, with IEEE infinities and NaNs at zero."""
    if device is not None or isinstance(out, Operators) or _on_gpu() or isinstance(x, Operators) or isinstance(y, Operators):
        return _real("divide", x, y, out=out, device=device)
    if out is not None:
        return _native.divide_into(x, y, out, binary)
    return _native.divide(x, y, binary)


@_native._fast_fmod
def fmod(x: ArrayLike, y: ArrayLike, *, out: RealArray | None = None, device=None) -> RealArray | float:
    """Remainder after truncating the quotient, with the sign of x."""
    if device is not None or isinstance(out, Operators) or _on_gpu() or isinstance(x, Operators) or isinstance(y, Operators):
        return _real("fmod", x, y, out=out, device=device)
    if out is not None:
        return _native.fmod_into(x, y, out, binary)
    return _native.fmod(x, y, binary)


@_native._fast_multiply_add
def multiply_add(x: ArrayLike, y: ArrayLike, z: ArrayLike, *, out: RealArray | None = None, device=None) -> RealArray | float:
    """Evaluate x*y + z in one pass, rounding the product before addition."""
    if device is not None or isinstance(out, Operators) or _on_gpu() or isinstance(x, Operators) or isinstance(y, Operators) or isinstance(z, Operators):
        return _real("multiply_add", x, y, z, out=out, device=device)
    return _native.multiply_add_into(x, y, z, out, ternary)

# The original MPFR harness has scalar real references for this subset.
_REAL_KERNELS = tuple(n for n in __all__ if n not in ("BigInt", "FixedPoint"))
_extra = ("negate", "rint", "copysign", "nextafter", "fma", "floor_divide", "remainder",
          "ieee_remainder", "divmod", "minimum", "maximum", "fmin", "fmax", "clip", "isfinite",
          "isnan", "isinf", "signbit", "equal", "not_equal", "less", "less_equal", "greater",
          "greater_equal", "logical_and", "logical_or", "logical_xor", "logical_not", "where")
for _op in _extra:
    globals()[_op] = _function(_op)
__all__ += list(_extra)
