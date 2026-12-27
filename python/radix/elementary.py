"""Real elementary functions. Angles are in radians."""

from ._core import elementary as _native
from ._elementwise import kernel as _kernel, typed as _typed
from ._expression import FRONTENDS as _frontends, function as _function

sqrt = _kernel(_native, "sqrt", "Nonnegative square root. Negative arguments yield NaN.")
exp = _kernel(_native, "exp", "Natural exponential.")
expm1 = _kernel(_native, "expm1", "exp(x) - 1 with a direct expansion near zero.")
exp2 = _kernel(_native, "exp2", "Base-two exponential.")
log = _kernel(_native, "log", "Natural logarithm. Zero gives negative infinity.")
log1p = _kernel(_native, "log1p", "Natural logarithm of 1 + x with a correction near zero.")
log2 = _kernel(_native, "log2", "Base-two logarithm.")
log10 = _kernel(_native, "log10", "Base-ten logarithm.")
sin = _kernel(_native, "sin", "Sine of x in radians.")
cos = _kernel(_native, "cos", "Cosine of x in radians.")
tan = _kernel(_native, "tan", "Tangent of x in radians.")
asin = _kernel(_native, "asin", "Principal arcsine in radians on [-1, 1].")
acos = _kernel(_native, "acos", "Principal arccosine in radians on [-1, 1].")
atan = _kernel(_native, "atan", "Principal arctangent in radians.")
sinh = _kernel(_native, "sinh", "Hyperbolic sine.")
cosh = _kernel(_native, "cosh", "Hyperbolic cosine.")
tanh = _kernel(_native, "tanh", "Hyperbolic tangent.")
asinh = _kernel(_native, "asinh", "Inverse hyperbolic sine.")
acosh = _kernel(_native, "acosh", "Inverse hyperbolic cosine on [1, infinity).")
atanh = _kernel(_native, "atanh", "Inverse hyperbolic tangent on [-1, 1].")
cbrt = _kernel(_native, "cbrt", "Real cube root.")
sinpi = _kernel(_native, "sinpi", "Sine of pi*x, exact at integers and half-integers.")
cospi = _kernel(_native, "cospi", "Cosine of pi*x, exact at integers and half-integers.")

pow = _kernel(_native, "pow", "Real x raised to y. Negative finite bases require integer exponents.")
atan2 = _kernel(_native, "atan2", "Signed angle of (x, y) in radians, taking y first.")
hypot = _kernel(_native, "hypot", "Euclidean length of (x, y), with scaling for extreme magnitudes.")

_sincos = _function("sincos", real_only=True)
_frexp = _function("frexp", real_only=True)
_modf = _function("modf", real_only=True)
ldexp = _typed(_native, "ldexp", "Scale x by two raised to the integer exponent.", real_only=True)


@_native._fast_frexp
def frexp(x, *, out=None, device=None):
    """Return the binary significand and an int32 exponent. Zero and nonfinite values have exponent zero."""
    return _frexp(x, out=out, device=device)


@_native._fast_modf
def modf(x, *, out=None, device=None):
    """Split x into fractional and integral parts, each with the sign of x."""
    return _modf(x, out=out, device=device)


@_native._fast_sincos
def sincos(x, *, out=None, device=None):
    """Return sine and cosine in radians. Supply a pair of arrays to reuse storage."""
    return _sincos(x, out=out, device=device)


@_native._fast_scalbn
def scalbn(x, exponent, *, out=None, device=None):
    """Scale by a signed integer power of two, with one final rounding."""
    return ldexp(x, exponent, out=out, device=device)


__all__ = [op for op, (api, _, _) in _frontends.items() if api == "elementary"]
__all__ += ["sincos", "frexp", "modf", "scalbn"]
