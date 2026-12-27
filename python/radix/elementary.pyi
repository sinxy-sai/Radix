from typing import TypeVar as _TypeVar, overload as _overload
from . import _signatures as _sig

__all__ = [
    "sqrt", "exp", "log", "sin", "cos", "exp2", "expm1", "log2", "log10", "log1p", "tan", "asin",
    "acos", "atan", "pow", "atan2", "hypot", "sinh", "cosh", "tanh", "asinh", "acosh", "atanh", "cbrt",
    "sinpi", "cospi", "ldexp", "sincos", "frexp", "modf", "scalbn",
]

_B = _TypeVar("_B", bound=_sig.Buffer)

sqrt: _sig.Unary[float]
exp: _sig.Unary[float]
log: _sig.Unary[float]
sin: _sig.Unary[float]
cos: _sig.Unary[float]
exp2: _sig.Unary[float]
expm1: _sig.Unary[float]
log2: _sig.Unary[float]
log10: _sig.Unary[float]
log1p: _sig.Unary[float]
tan: _sig.Unary[float]
asin: _sig.Unary[float]
acos: _sig.Unary[float]
atan: _sig.Unary[float]
sinh: _sig.Unary[float]
cosh: _sig.Unary[float]
tanh: _sig.Unary[float]
asinh: _sig.Unary[float]
acosh: _sig.Unary[float]
atanh: _sig.Unary[float]
cbrt: _sig.Unary[float]
sinpi: _sig.Unary[float]
cospi: _sig.Unary[float]
pow: _sig.Binary[float]
hypot: _sig.Binary[float]
sincos: _sig.Split[float, float]
modf: _sig.Split[float, float]
frexp: _sig.Split[float, int]

@_overload
def atan2(y: _sig.Input, x: _sig.Input, *, out: _B, device: _sig.Target = ...) -> _B: ...
@_overload
def atan2(y: _sig.Scalar, x: _sig.Scalar, *, out: None = ..., device: None = ...) -> float: ...
@_overload
def atan2(y: _sig.Input, x: _sig.Input,
          *, out: None = ..., device: _sig.Target = ...) -> _sig.Result[float]: ...

@_overload
def ldexp(x: _sig.Input, exponent: _sig.Input, *, out: _B, device: _sig.Target = ...) -> _B: ...
@_overload
def ldexp(x: _sig.Scalar, exponent: _sig.Scalar, *, out: None = ..., device: None = ...) -> float: ...
@_overload
def ldexp(x: _sig.Input, exponent: _sig.Input,
          *, out: None = ..., device: _sig.Target = ...) -> _sig.Result[float]: ...

scalbn = ldexp
