"""Arbitrary-precision integers, binary fixed point and real elementwise arithmetic."""

from ._core import arithmetic as _native
from ._elementwise import kernel as _kernel, typed as _typed
from ._expression import FRONTENDS as _frontends, function as _function

BigInt = _native.BigInt
FixedPoint = _native.FixedPoint

abs = _kernel(_native, "abs", "Magnitude, with positive zero for either signed zero.")
trunc = _kernel(_native, "trunc", "Discard fractional bits toward zero.")
floor = _kernel(_native, "floor", "Largest integer no greater than x, in the input floating format.")
ceil = _kernel(_native, "ceil", "Smallest integer no less than x, in the input floating format.")
round = _kernel(_native, "round", "Round to nearest, with ties away from zero.")
negate = _kernel(_native, "negate", "Change the sign of each real or complex value.")
rint = _kernel(_native, "rint", "Round to nearest with ties to even, preserving the sign of zero.")

add = _kernel(_native, "add", "Elementwise sum.")
subtract = _kernel(_native, "subtract", "Subtract y from x.")
multiply = _kernel(_native, "multiply", "Elementwise product.")
divide = _kernel(_native, "divide", "Floating division, with IEEE infinities and NaNs at zero.")
fmod = _kernel(_native, "fmod", "Remainder after truncating the quotient, with the sign of x.")
copysign = _kernel(_native, "copysign", "Combine the magnitude of x with the sign of y.")
minimum = _kernel(_native, "minimum", "Smaller value, propagating NaNs and preferring negative zero.")
maximum = _kernel(_native, "maximum", "Larger value, propagating NaNs and preferring positive zero.")
fmin = _kernel(_native, "fmin", "Smaller value, ignoring a single NaN.")
fmax = _kernel(_native, "fmax", "Larger value, ignoring a single NaN.")
nextafter = _kernel(_native, "nextafter", "Next representable value after x in the direction of y.")
ieee_remainder = _kernel(_native, "ieee_remainder", "Remainder after rounding the quotient to nearest with ties to even.")
floor_divide = _kernel(_native, "floor_divide", "Quotient associated with a remainder having the sign of y.")
remainder = _kernel(_native, "remainder", "Remainder after floor division, with the sign of y.")

multiply_add = _kernel(_native, "multiply_add", "Evaluate x*y + z in one pass, rounding the product before addition.")
fma = _kernel(_native, "fma", "Evaluate x*y + z with one final rounding.")
clip = _kernel(_native, "clip", "Limit x to the interval from lo to hi, propagating NaNs.")


def _mask(name, doc):
    return _typed(_native, name, doc)


isfinite = _mask("isfinite", "True for finite values. For a complex input both components must be finite.")
isnan = _mask("isnan", "True if the value or either complex component is NaN.")
isinf = _mask("isinf", "True if the value or either complex component is infinite.")
signbit = _mask("signbit", "True if the sign bit is set, including for negative zero.")

equal = _mask("equal", "Compare x and y for equality after broadcasting.")
not_equal = _mask("not_equal", "True where x and y differ, including unordered comparisons with NaN.")
less = _mask("less", "True where x < y for real inputs.")
less_equal = _mask("less_equal", "True where x <= y for real inputs.")
greater = _mask("greater", "True where x > y for real inputs.")
greater_equal = _mask("greater_equal", "True where x >= y for real inputs.")

logical_and = _mask("logical_and", "True where both boolean masks are true.")
logical_or = _mask("logical_or", "True where either boolean mask is true.")
logical_xor = _mask("logical_xor", "True where exactly one of the boolean masks is true.")
logical_not = _mask("logical_not", "Invert a boolean mask.")

where = _mask("where", "Select x where the boolean condition is true and y elsewhere. All inputs broadcast.")

_divmod = _function("divmod", real_only=True)


@_native._fast_divmod
def divmod(x, y, *, out=None, device=None):
    """Return floor_divide(x, y) and remainder(x, y). Supply a pair of destinations to reuse storage."""
    return _divmod(x, y, out=out, device=device)


__all__ = ["BigInt", "FixedPoint", *(op for op, (api, _, _) in _frontends.items()
                                     if api in ("arithmetic_real", "arithmetic")), "divmod"]
