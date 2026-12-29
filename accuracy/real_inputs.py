"""Deterministic real inputs and MPFR targets for all execution paths."""
import operator

import gmpy2 as g
import numpy as np

from .sweep32 import OPS, turn


ARITHMETIC = (
    "add", "subtract", "multiply", "divide", "fma", "multiply_add",
    "fmod", "ieee_remainder", "remainder", "floor_divide",
)


def arguments(name, dtype, n):
    info = np.finfo(dtype)
    p = info.nmant
    rng = np.random.default_rng(120229 + n + info.bits)
    small = info.smallest_subnormal
    anchor = np.array([
        0., 1., -1., .5, -.5, 2., -2., 1.5, 3., 1/3, 1/5, 1/7, np.pi, np.pi/2,
        np.pi/4, np.log(2), 2.**p, 2.**(-p), info.max, info.tiny, small, 2*small,
        3*small, 7*small, np.inf, np.nan,
    ], dtype)
    fixed = np.concatenate([anchor, -anchor, np.nextafter(anchor, dtype(0)),
                            np.nextafter(anchor, dtype(10)), np.nextafter(-anchor, dtype(-10))])

    def span(low=-1., high=1.):
        return rng.uniform(low, high, n).astype(dtype)

    def powers():
        return rng.integers(info.minexp - p, info.maxexp, n)

    def wide():
        return np.ldexp(span(), powers())

    def near_zero():
        return np.ldexp(span(), rng.integers(-3*p, 1, n))

    def tiny():
        return np.ldexp(span(-2, 2), info.minexp)

    def adjacent(x):
        signs = rng.choice(np.array([-np.inf, np.inf], dtype), n)
        return np.nextafter(np.broadcast_to(np.asarray(x, dtype), (n,)), signs)

    if name == "pow" or name in ARITHMETIC:
        x, y = wide(), wide()
        a, b = span(-3, 3), span(-5, 5)
        px, py = rng.integers(-p-3, p+4, (2, n))
        one = 1 + near_zero()
        left = [np.repeat(fixed, len(fixed)), a, x, x, tiny(), x, x, span(.25, 4),
                one, one, 2.**span(), np.ldexp(span(.5, 1.), px)]
        right = [np.tile(fixed, len(fixed)), b, y, adjacent(x), tiny(), tiny(),
                 adjacent(np.ldexp(x, px)), span(-20., 20.), span(-128, 128),
                 wide(), span(-info.maxexp, info.maxexp), np.ldexp(span(.5, 1.), py)]
        if name == "pow":
            left += [abs(x), abs(x), one, abs(a), abs(a), a, np.ldexp(np.ones(n, dtype), powers())]
            right += [span(-3, 3), span(-.01, .01), np.ldexp(span(), rng.integers(0, p+5, n)),
                      span(-3, 3), rng.choice(np.array([.5, .25, -1., -2., -.5, 2., 3., 5.], dtype), n),
                      rng.integers(-63, 64, n), span(-5, 5)]
        x, y = (np.concatenate(v).astype(dtype) for v in (left, right))
        if name in ("fma", "multiply_add"):
            z = -x*y
            z[1::2] = np.nextafter(z[1::2], x[1::2])
            z[2::3] = np.resize(wide(), len(z[2::3]))
            return x, y, z
        return x, y

    x = wide()
    a = span()
    values = [fixed, a, x, tiny(), near_zero(), 1+near_zero(), -1+near_zero(), span(-10, 10)]
    if name in ("sqrt", "cbrt", "log", "log2", "log10", "log1p", "acosh"):
        b = np.ldexp(np.ones(n, dtype), powers())
        values += [abs(wide()), b, adjacent(b), abs(x), 1+abs(wide()), span(.5, 2), 1+abs(near_zero())]
    if name in ("exp", "exp2", "expm1", "sinh", "cosh", "tanh"):
        b = span(-info.maxexp-p, info.maxexp+1)
        values += [b, b*np.log(dtype(2)), adjacent(np.log(info.max)), adjacent(np.log(small)),
                   adjacent(np.log(info.tiny)), adjacent(np.rint(b)), np.rint(b)]
    if name in ("sin", "cos", "tan", "sinpi", "cospi"):
        a = np.ldexp(span(), rng.integers(0, p+1, n))
        b = np.rint(a*2)*dtype(.5)
        values += [a, adjacent(b), adjacent(b*dtype(np.pi)), span(-1000, 1000),
                   adjacent(np.round(span(-50, 50))*dtype(np.pi/2)), wide()]
    if name in ("atan", "asin", "acos", "asinh", "atanh"):
        values += [span(), span(-2, 2), span(-1.e-4, 1.e-4), a*(1+dtype(2.**-p))]
    return (np.concatenate(values).astype(dtype),)


def floor_quotient(x, y):
    if not y or not x:
        return x / y
    if not g.is_finite(x) or g.is_nan(y):
        return g.mpfr("nan")
    if g.is_infinite(y):
        return g.mpfr(-1 if g.is_signed(x) != g.is_signed(y) else 0)
    return g.mpfr(g.mpq(x) // g.mpq(y))


def floor_remainder(x, y):
    r = g.fmod(x, y)
    if g.is_nan(r):
        return r
    if not r:
        return g.copy_sign(r, y)
    return r + y if g.is_signed(r) != g.is_signed(y) else r


REFERENCES = {
    "pow": operator.pow, "add": operator.add, "subtract": operator.sub,
    "multiply": operator.mul, "divide": operator.truediv, "multiply_add": lambda a, b, c: a*b+c,
    "ieee_remainder": g.remainder, "floor_divide": floor_quotient, "remainder": floor_remainder,
}


def reference(name, dtype, args):
    bits = np.finfo(dtype).bits
    if name in ("sinpi", "cospi"):
        # Reduce before multiplication by pi, including for huge integers.
        return np.array([turn(name, float(x), bits) if np.isfinite(x) else np.nan
                         for x in args[0]], dtype)
    fn = REFERENCES.get(name) or getattr(g, name)
    # MPFR rounds each operation directly in the destination format.
    # In particular multiply_add incurs two roundings, unlike fma.
    with g.ieee(bits):
        return np.fromiter((float(fn(*(g.mpfr(float(x)) for x in xs))) for xs in zip(*args, strict=True)),
                           dtype, count=len(args[0]))


def cases(dtype, count, only=None):
    names = (ARITHMETIC if only != "elementary" else ()) + (OPS + ("pow",) if only != "arithmetic" else ())
    for name in names:
        with np.errstate(all="ignore"):
            args = arguments(name, dtype, count)
            target = reference(name, dtype, args)
        yield "arithmetic" if name in ARITHMETIC else "elementary", name, args, target
