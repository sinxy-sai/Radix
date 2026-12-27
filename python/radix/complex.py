"""Complex arrays, elementary functions and compensated linear algebra."""
from ._elementwise import typed as _typed
from ._expression import FRONTENDS as _frontends
from ._planning import collective as _collective
from ._core import complex as _native


_elementwise = (*(op for op, (_, cx, _) in _frontends.items() if cx), "sincos")
__all__ = [*_elementwise, "abs", "dot", "vdot", "matvec", "vecmat", "matmul"]


def _entry(name, doc):
    return _typed(_native, name, doc, complex_domain=True)


add = _entry("add", "Add x and y in the complex domain.")
subtract = _entry("subtract", "Subtract y from x in the complex domain.")
multiply = _entry("multiply", "Compute the complex product without conjugation.")
divide = _entry("divide", "Divide x by y with scaling for extreme component magnitudes.")
negate = _entry("negate", "Reverse the sign of both components.")

conj = _entry("conj", "Complex conjugate. Reverse only the imaginary sign.")
real = _entry("real", "Real component in the corresponding real precision.")
imag = _entry("imag", "Imaginary component in the corresponding real precision.")
abs = _entry("abs", "Complex magnitude, returned in the corresponding real precision.")
angle = _entry("angle", "Principal argument in radians, using the signs of both zero components.")

sqrt = _entry("sqrt", "Principal square root. The imaginary sign selects the side of the negative real axis.")
exp = _entry("exp", "Complex exponential.")
exp2 = _entry("exp2", "Base-two complex exponential.")
expm1 = _entry("expm1", "Complex exponential minus one, retaining small increments near zero.")
log = _entry("log", "Principal complex logarithm. The imaginary component is the argument in radians.")
log2 = _entry("log2", "Principal base-two complex logarithm.")
log10 = _entry("log10", "Principal base-ten complex logarithm.")
log1p = _entry("log1p", "Principal logarithm of 1 + x, retaining small increments near zero.")
pow = _entry("pow", "Complex x raised to y using the principal branch.")

sin = _entry("sin", "Complex sine in radians.")
cos = _entry("cos", "Complex cosine in radians.")
sincos = _entry("sincos", "Return sine and cosine in radians. Supply two destinations as a pair in out.")
tan = _entry("tan", "Complex tangent in radians.")
asin = _entry("asin", "Principal complex arcsine in radians.")
acos = _entry("acos", "Principal complex arccosine in radians.")
atan = _entry("atan", "Principal complex arctangent in radians.")

sinh = _entry("sinh", "Complex hyperbolic sine.")
cosh = _entry("cosh", "Complex hyperbolic cosine.")
tanh = _entry("tanh", "Complex hyperbolic tangent.")
asinh = _entry("asinh", "Principal inverse hyperbolic sine.")
acosh = _entry("acosh", "Principal inverse hyperbolic cosine.")
atanh = _entry("atanh", "Principal inverse hyperbolic tangent.")


@_native._fast_dot
def dot(x, y, *, device=None, out=None):
    """Return the bilinear dot product of two equal-length vectors."""
    return _collective("dot", x, y, complex_domain=True, device=device, out=out)


@_native._fast_vdot
def vdot(x, y, *, device=None, out=None):
    """Flatten the operands in row order and conjugate the first for the dot product."""
    return _collective("vdot", x, y, complex_domain=True, device=device, out=out)


@_native._fast_matvec
def matvec(x, y, *, device=None, out=None):
    """Return the complex matrix-vector product without conjugation."""
    return _collective("matvec", x, y, complex_domain=True, device=device, out=out)


@_native._fast_vecmat
def vecmat(x, y, *, device=None, out=None):
    """Return the complex vector-matrix product without conjugation."""
    return _collective("vecmat", x, y, complex_domain=True, device=device, out=out)


@_native._fast_matmul
def matmul(x, y, *, device=None, out=None):
    """Return the matrix product of shapes (m, k) and (k, n)."""
    return _collective("matmul", x, y, complex_domain=True, device=device, out=out)
