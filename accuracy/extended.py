"""Reproducible MPFR/MPC comparisons for the new elementary operations."""
import argparse
import csv
from pathlib import Path

import gmpy2 as g
import numpy as np

from .check import ulps
from radix import arithmetic as ar, complex as cx, elementary as el, gpu


def real_cases(dtype, count):
    bits = np.finfo(dtype).bits
    rng = np.random.default_rng(1900 + bits)
    x = rng.uniform(-.999, .999, count).astype(dtype)
    y = rng.uniform(-1, 1, count).astype(dtype)
    unary = {"cbrt": g.cbrt, "sinh": g.sinh, "cosh": g.cosh, "tanh": g.tanh,
             "asinh": g.asinh, "atanh": g.atanh, "acosh": g.acosh,
             "sinpi": lambda v: g.sin(g.const_pi()*v),
             "cospi": lambda v: g.cos(g.const_pi()*v)}
    for name, fn in unary.items():
        values = x + dtype(2) if name == "acosh" else x
        yield name, getattr(el, name), (values,), rounded(fn, (values,), bits)
    for name, op, ref, args in (("hypot", el.hypot, g.hypot, (x, y)),
                                 ("fma", ar.fma, g.fma, (x, y, -x))):
        yield name, op, args, rounded(ref, args, bits)


def rounded(fn, args, bits):
    # Round once to the destination precision before converting to a Python float.
    with g.context(precision=256):
        reference = [fn(*(g.mpfr(float(v)) for v in point)) for point in zip(*args)]
    with g.ieee(bits):
        return [float(+v) for v in reference]


def rounded_complex(values, dtype):
    # Extract both components in the original MPC context. Accessing
    # .real or .imag under a narrower exponent range can round early.
    pairs = [(z.real, z.imag) for z in values]
    return rounded_components(pairs, dtype)


def rounded_components(pairs, dtype):
    with g.ieee(np.finfo(dtype).bits):
        return np.array([complex(+x, +y) for x, y in pairs], dtype)


def complex_cases(dtype, count=0, *, components=False):
    rng = np.random.default_rng(1919)
    fixed = [.125+.25j, -.3-.75j, .875-.25j, -2.+1.25j, 1.125+.25j]
    random = rng.uniform(-2, 2, count) + 1j*rng.uniform(-2, 2, count)
    x = np.asarray([*fixed, *random], dtype)
    for name in ("sqrt", "log", "exp", "sin", "cos", "tan", "asin", "acos", "atan",
                 "sinh", "cosh", "tanh", "asinh", "acosh", "atanh", "exp2", "log2", "log10",
                 "log1p", "expm1", "pow"):
        def reference(z):
            if name == "pow":
                return z**z
            if name == "exp2":
                return g.exp(z*g.log(2))
            if name == "log2":
                return g.log(z)/g.log(2)
            if name == "log10":
                return g.log(z)/g.log(10)
            if name == "log1p":
                return g.log(1+z)
            if name == "expm1":
                return g.exp(z)-1
            return getattr(g, name)(z)

        with g.context(precision=256):
            values = (reference(g.mpc(complex(z))) for z in x)
            expected = rounded_complex(values, dtype) if components else list(map(complex, values))
        yield name, getattr(cx, name), (x, x) if name == "pow" else (x,), expected


def compare(count):
    for dtype in (np.float32, np.float64, np.complex64, np.complex128):
        bits = np.finfo(dtype).bits
        complex_input = np.dtype(dtype).kind == "c"
        cases = complex_cases(dtype, count) if complex_input else real_cases(dtype, count)
        for name, op, args, expected in cases:
            for d in ("cpu", *gpu.devices()):
                if d != "cpu" and not d.supports(name, dtype):
                    continue
                device = "cpu" if d == "cpu" else f"gpu:{d.index} {d.backend}"
                actual = op(*args, device=d)
                if actual.shape != args[0].shape or actual.dtype != dtype:
                    raise AssertionError((device, name, actual.dtype, actual.shape))
                if complex_input:
                    # A component's relative error is unbounded near a zero.
                    # Compare the complex difference to a mixed absolute/relative scale.
                    unit = "abs_error/(eps*max(1,abs(ref)))"
                    scale = np.finfo(dtype).eps * np.maximum(1, np.abs(expected))
                    worst = float(np.max(np.abs(actual-expected) / scale))
                else:
                    unit = "ULP"
                    worst = max(ulps(float(a), b, bits) for a, b in zip(actual, expected))
                yield device, dtype.__name__, name, len(expected), unit, worst


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=256)
    parser.add_argument("--csv", type=Path, required=True)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("samples must be positive")
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(("device", "dtype", "function", "samples", "metric", "worst"))
        for row in compare(args.samples):
            print(*row, flush=True)
            writer.writerow(row)
            f.flush()
