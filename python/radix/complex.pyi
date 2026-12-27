import numpy as _np
from . import _signatures as _sig

__all__ = [
    "add", "subtract", "multiply", "divide", "negate", "sqrt", "exp", "log", "sin", "cos", "conj",
    "exp2", "expm1", "log2", "log10", "log1p", "tan", "asin", "acos", "atan", "pow", "sinh", "cosh",
    "tanh", "asinh", "acosh", "atanh", "real", "imag", "angle", "sincos", "abs", "dot", "vdot",
    "matvec", "vecmat", "matmul",
]

add: _sig.Binary[complex]
subtract: _sig.Binary[complex]
multiply: _sig.Binary[complex]
divide: _sig.Binary[complex]
pow: _sig.Binary[complex]
negate: _sig.Unary[complex]
sqrt: _sig.Unary[complex]
exp: _sig.Unary[complex]
log: _sig.Unary[complex]
sin: _sig.Unary[complex]
cos: _sig.Unary[complex]
conj: _sig.Unary[complex]
exp2: _sig.Unary[complex]
expm1: _sig.Unary[complex]
log2: _sig.Unary[complex]
log10: _sig.Unary[complex]
log1p: _sig.Unary[complex]
tan: _sig.Unary[complex]
asin: _sig.Unary[complex]
acos: _sig.Unary[complex]
atan: _sig.Unary[complex]
sinh: _sig.Unary[complex]
cosh: _sig.Unary[complex]
tanh: _sig.Unary[complex]
asinh: _sig.Unary[complex]
acosh: _sig.Unary[complex]
atanh: _sig.Unary[complex]
real: _sig.Unary[float]
imag: _sig.Unary[float]
angle: _sig.Unary[float]
abs: _sig.Unary[float]
sincos: _sig.Split[complex, complex]

def dot(x: _sig.Input, y: _sig.Input,
        *, device: _sig.Target = ..., out: _sig.Out = ...) -> _sig.Result[_np.complex64 | _np.complex128]: ...
def vdot(x: _sig.Input, y: _sig.Input,
         *, device: _sig.Target = ..., out: _sig.Out = ...) -> _sig.Result[_np.complex64 | _np.complex128]: ...
def matvec(x: _sig.Input, y: _sig.Input,
           *, device: _sig.Target = ..., out: _sig.Out = ...) -> _sig.Buffer | _sig.Expression: ...
def vecmat(x: _sig.Input, y: _sig.Input,
           *, device: _sig.Target = ..., out: _sig.Out = ...) -> _sig.Buffer | _sig.Expression: ...
def matmul(x: _sig.Input, y: _sig.Input,
           *, device: _sig.Target = ..., out: _sig.Out = ...) -> _sig.Buffer | _sig.Expression: ...
