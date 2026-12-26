"""Real elementary functions. Angles are in radians."""

from numpy.typing import ArrayLike

from ._arrays import RealArray, binary, unary
from ._core import elementary as _native
from ._expression import Operators, _real, function as _function
from ._core.core import on_gpu as _on_gpu

__all__ = [
    "sqrt", "exp", "expm1", "exp2", "log", "log1p", "log2", "log10", "pow",
    "sin", "cos", "tan", "asin", "acos", "atan", "atan2",
]


@_native._fast_sqrt
def sqrt(x: ArrayLike, *, out: RealArray | None = None, device=None) -> RealArray | float:
    """Nonnegative square root. Negative arguments yield NaN."""
    if device is not None or isinstance(out, Operators) or _on_gpu() or isinstance(x, Operators):
        return _real("sqrt", x, out=out, device=device)
    if out is not None:
        return _native.sqrt_into(x, out, unary)
    return _native.sqrt(x, unary)


@_native._fast_exp
def exp(x: ArrayLike, *, out: RealArray | None = None, device=None) -> RealArray | float:
    """Natural exponential."""
    if device is not None or isinstance(out, Operators) or _on_gpu() or isinstance(x, Operators):
        return _real("exp", x, out=out, device=device)
    if out is not None:
        return _native.exp_into(x, out, unary)
    return _native.exp(x, unary)


@_native._fast_expm1
def expm1(x: ArrayLike, *, out: RealArray | None = None, device=None) -> RealArray | float:
    """exp(x) - 1 with a direct expansion near zero."""
    if device is not None or isinstance(out, Operators) or _on_gpu() or isinstance(x, Operators):
        return _real("expm1", x, out=out, device=device)
    if out is not None:
        return _native.expm1_into(x, out, unary)
    return _native.expm1(x, unary)


@_native._fast_exp2
def exp2(x: ArrayLike, *, out: RealArray | None = None, device=None) -> RealArray | float:
    """Base-two exponential."""
    if device is not None or isinstance(out, Operators) or _on_gpu() or isinstance(x, Operators):
        return _real("exp2", x, out=out, device=device)
    if out is not None:
        return _native.exp2_into(x, out, unary)
    return _native.exp2(x, unary)


@_native._fast_log
def log(x: ArrayLike, *, out: RealArray | None = None, device=None) -> RealArray | float:
    """Natural logarithm. Zero gives negative infinity."""
    if device is not None or isinstance(out, Operators) or _on_gpu() or isinstance(x, Operators):
        return _real("log", x, out=out, device=device)
    if out is not None:
        return _native.log_into(x, out, unary)
    return _native.log(x, unary)


@_native._fast_log1p
def log1p(x: ArrayLike, *, out: RealArray | None = None, device=None) -> RealArray | float:
    """Natural logarithm of 1 + x with a correction near zero."""
    if device is not None or isinstance(out, Operators) or _on_gpu() or isinstance(x, Operators):
        return _real("log1p", x, out=out, device=device)
    if out is not None:
        return _native.log1p_into(x, out, unary)
    return _native.log1p(x, unary)


@_native._fast_log2
def log2(x: ArrayLike, *, out: RealArray | None = None, device=None) -> RealArray | float:
    """Base-two logarithm."""
    if device is not None or isinstance(out, Operators) or _on_gpu() or isinstance(x, Operators):
        return _real("log2", x, out=out, device=device)
    if out is not None:
        return _native.log2_into(x, out, unary)
    return _native.log2(x, unary)


@_native._fast_log10
def log10(x: ArrayLike, *, out: RealArray | None = None, device=None) -> RealArray | float:
    """Base-ten logarithm."""
    if device is not None or isinstance(out, Operators) or _on_gpu() or isinstance(x, Operators):
        return _real("log10", x, out=out, device=device)
    if out is not None:
        return _native.log10_into(x, out, unary)
    return _native.log10(x, unary)


@_native._fast_sin
def sin(x: ArrayLike, *, out: RealArray | None = None, device=None) -> RealArray | float:
    """Sine of x in radians."""
    if device is not None or isinstance(out, Operators) or _on_gpu() or isinstance(x, Operators):
        return _real("sin", x, out=out, device=device)
    if out is not None:
        return _native.sin_into(x, out, unary)
    return _native.sin(x, unary)


@_native._fast_cos
def cos(x: ArrayLike, *, out: RealArray | None = None, device=None) -> RealArray | float:
    """Cosine of x in radians."""
    if device is not None or isinstance(out, Operators) or _on_gpu() or isinstance(x, Operators):
        return _real("cos", x, out=out, device=device)
    if out is not None:
        return _native.cos_into(x, out, unary)
    return _native.cos(x, unary)


@_native._fast_tan
def tan(x: ArrayLike, *, out: RealArray | None = None, device=None) -> RealArray | float:
    """Tangent of x in radians."""
    if device is not None or isinstance(out, Operators) or _on_gpu() or isinstance(x, Operators):
        return _real("tan", x, out=out, device=device)
    if out is not None:
        return _native.tan_into(x, out, unary)
    return _native.tan(x, unary)


@_native._fast_asin
def asin(x: ArrayLike, *, out: RealArray | None = None, device=None) -> RealArray | float:
    """Principal arcsine in radians on [-1, 1]."""
    if device is not None or isinstance(out, Operators) or _on_gpu() or isinstance(x, Operators):
        return _real("asin", x, out=out, device=device)
    if out is not None:
        return _native.asin_into(x, out, unary)
    return _native.asin(x, unary)


@_native._fast_acos
def acos(x: ArrayLike, *, out: RealArray | None = None, device=None) -> RealArray | float:
    """Principal arccosine in radians on [-1, 1]."""
    if device is not None or isinstance(out, Operators) or _on_gpu() or isinstance(x, Operators):
        return _real("acos", x, out=out, device=device)
    if out is not None:
        return _native.acos_into(x, out, unary)
    return _native.acos(x, unary)


@_native._fast_atan
def atan(x: ArrayLike, *, out: RealArray | None = None, device=None) -> RealArray | float:
    """Principal arctangent in radians."""
    if device is not None or isinstance(out, Operators) or _on_gpu() or isinstance(x, Operators):
        return _real("atan", x, out=out, device=device)
    if out is not None:
        return _native.atan_into(x, out, unary)
    return _native.atan(x, unary)


@_native._fast_pow
def pow(x: ArrayLike, y: ArrayLike, *, out: RealArray | None = None, device=None) -> RealArray | float:
    """Real x raised to y. Negative finite bases require integer exponents."""
    if device is not None or isinstance(out, Operators) or _on_gpu() or isinstance(x, Operators) or isinstance(y, Operators):
        return _real("pow", x, y, out=out, device=device)
    if out is not None:
        return _native.pow_into(x, y, out, binary)
    return _native.pow(x, y, binary)


@_native._fast_atan2
def atan2(y: ArrayLike, x: ArrayLike, *, out: RealArray | None = None, device=None) -> RealArray | float:
    """Signed angle of (x, y) in radians, taking y first."""
    if device is not None or isinstance(out, Operators) or _on_gpu() or isinstance(y, Operators) or isinstance(x, Operators):
        return _real("atan2", y, x, out=out, device=device)
    if out is not None:
        return _native.atan2_into(y, x, out, binary)
    return _native.atan2(y, x, binary)

_REAL_KERNELS = tuple(__all__)
_extra = ("hypot", "cbrt", "sinh", "cosh", "tanh", "asinh", "acosh", "atanh",
          "sinpi", "cospi", "sincos", "frexp", "ldexp", "modf")
for _op in _extra:
    globals()[_op] = _function(_op, real_only=True)
scalbn = ldexp
__all__ += [*_extra, "scalbn"]
