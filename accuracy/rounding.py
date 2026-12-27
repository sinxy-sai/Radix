"""Search for rounding midpoints and certify the selected targets with MPFR."""

import argparse
import heapq
import json
import math
from pathlib import Path

import gmpy2 as g
import numpy as np

from accuracy.check import REFERENCES as BASE_REFERENCES, neighbors, ulps
from benchmarks.compare import evaluate


REFERENCES = {**BASE_REFERENCES, **{name: getattr(g, name) for name in
              ("hypot", "cbrt", "sinh", "cosh", "tanh", "asinh", "acosh", "atanh")}}


def same(a, b):
    if math.isnan(a):
        return math.isnan(b)
    return a == b and (a != 0 or math.copysign(1, a) == math.copysign(1, b))


def certified(name, args, bits):
    """Round outward independently, doubling precision until both bounds agree."""
    with g.context(precision=64):
        inputs = tuple(g.mpfr(float(x)) for x in args)
    fn = REFERENCES[name]
    target = g.ieee(bits)
    target.round = g.RoundToNearest
    for precision in (64, 128, 256, 512, 1024, 2048, 4096):
        with g.context(precision=precision, round=g.RoundDown):
            lower = fn(*inputs)
        with g.context(precision=precision, round=g.RoundUp):
            upper = fn(*inputs)
        with target:
            a, b = float(+lower), float(+upper)
        if same(a, b):
            return a, precision
    raise ArithmeticError(f"unresolved rounding for {name}{args} at {bits} bits")


def domains(rng, n):
    positive = rng.uniform(.01, 10., n)
    for name in ("sqrt", "log", "log2", "log10"):
        yield name, positive
    yield "log1p", rng.uniform(-.99, 1., n)
    for name in ("exp", "exp2", "expm1"):
        yield name, rng.uniform(-10., 10., n)
    yield "pow", rng.uniform(.5, 2., n), rng.uniform(-100., 100., n)
    angles = rng.uniform(-1e6, 1e6, n)
    for name in ("sin", "cos", "tan"):
        yield name, angles
    for name in ("asin", "acos"):
        yield name, rng.uniform(-1., 1., n)
    yield "atan", rng.uniform(-2., 2., n)
    yield "atan2", rng.uniform(-2., 2., n), rng.uniform(-2., 2., n)


def closest(name, args, bits, count):
    # 96 bits suffice for ranking candidates. Never use this approximation
    # for the verdict, even if it appears to be exactly at a midpoint.
    p = 24 if bits == 32 else 53
    emin = -126 if bits == 32 else -1022

    def distance(i):
        t = abs(REFERENCES[name](*(g.mpfr(float(a[i])) for a in args)))
        if not t or not g.is_finite(t):
            return math.inf
        shift = p - max(emin + 1, g.get_exp(t))
        return float(abs(g.frac(g.mul_2exp(t, shift)) - .5))

    with g.context(precision=96, round=g.RoundToNearest):
        indices = heapq.nsmallest(count, range(len(args[0])), key=distance)
    return tuple(a[indices] for a in args)


def focused_domains(rng, n):
    # Keep the whole angle distribution inside the scalar rotation range.
    # Mix the near-one shortcut with the full logarithm table.
    positive = rng.uniform(.5, 2., n)
    positive[::2] = 1 + rng.uniform(-1/128, 1/128, len(positive[::2]))
    for name in ("log", "log2", "log10"):
        yield name, positive
    yield "log1p", positive - 1
    angles = rng.uniform(-4096., 4096., n)
    angles[::4] = rng.uniform(-1/128, 1/128, len(angles[::4]))
    for name in ("sin", "cos", "tan"):
        yield name, angles


def trig_domains(rng, n):
    # Include short series, ordinary angles and fixed-point reduction.
    angles = rng.uniform(-8., 8., n)
    angles[::4] *= 2.**-10
    angles[1::4] = np.ldexp(angles[1::4], rng.integers(20, 1021, len(angles[1::4])))
    for name in ("sin", "cos", "tan"):
        yield name, angles
    values = rng.uniform(-1., 1., n)
    for name in ("asin", "acos"):
        yield name, values
    yield "atan", 4*values
    yield "atan2", values, rng.uniform(-1., 1., n)


def trig_edges():
    """Select actual midpoint neighborhoods using the leading Taylor correction."""
    with g.context(precision=256, round=g.RoundToNearest):
        # Solve x^3/6 or x^3/3 = 0.5 ulp(x) in the indicated binade.
        s = float(g.cbrt(g.mpfr(3)*2**-78))
        t = float(g.cbrt(g.mpfr(1.5)*2**-79))
        c = float(g.sqrt(g.mpfr(2)**-53))
        a = float(g.const_pi()/2 - g.mpfr(math.pi/2) - 2**-53)
    centers = dict(sin=s, cos=c, tan=t, asin=s, acos=a, atan=t)
    inputs = {(64, name): (neighbors([value], np.float64),) for name, value in centers.items()}
    # Include dyadic ratios exactly on a subnormal midpoint and both sides.
    tiny = float(np.finfo(float).smallest_subnormal)
    numerators = [tiny, 3*tiny, 7*tiny, 15*tiny, 2.**-1022-tiny, 2.**-1021-tiny]
    ratios = [(z, 1.) for z in neighbors([t], np.float64)]
    ratios.extend((sign*y, x) for y in numerators for x in neighbors([2.], np.float64)
                  for sign in (-1., 1.))
    inputs[64, "atan2"] = tuple(np.array(v) for v in zip(*ratios, strict=True))
    return inputs


def origin_edges():
    """Generate neighborhoods of rounding transitions near zero for binary64."""
    centers = {}
    with g.context(precision=224):
        # For the odd functions solve f(x)-x=(k+1/2)*ulp(x) with its
        # actual sign. The cubic model supplies the start and derivative.
        # These estimates only select test inputs. All answers are later
        # evaluated independently with directed rounding.
        for name, divisor in (("sin", -6), ("asin", 6), ("tan", 3), ("atan", -3)):
            group = []
            for exponent in range(-27, -21):
                left = g.mpfr(2)**exponent
                spacing = left * 2**-52
                for k in range(1024):
                    offset = (k + .5) * spacing * (1 if divisor > 0 else -1)
                    x = g.cbrt(offset * divisor)
                    if x < left:
                        continue
                    if x >= 2 * left:
                        break
                    for _ in range(2):
                        x -= (REFERENCES[name](x) - x - offset) * divisor / (3 * x * x)
                    group.append(float(x))
            centers[name] = group
        # cos(x) is just below one. acos(x) is on either side of pi/2.
        centers["cos"] = [float(g.acos(1 - (k + .5) * g.mpfr(2)**-53)) for k in range(1026)]
        centers["acos"] = [float(g.cos(g.mpfr(math.pi / 2) + (k + .5) * 2**-52))
                           for k in range(-1026, 1026)]

    rng = np.random.default_rng(9834)
    inputs = {}
    for name, group in centers.items():
        points = np.asarray(group)
        for _ in range(4):
            points = np.unique(neighbors(points, np.float64))
        seams = [2.**e for e in (-55, -42, -27, -21, -9, -8, -7, -6)]
        if name not in ("asin", "acos"):
            seams.extend([16., 4096.])
        radius = 2.**(-42 if name == "acos" else -7)
        x = np.concatenate((points, rng.uniform(-radius, radius, 4096), neighbors(seams, np.float64)))
        inputs[64, name] = (np.concatenate((x, -x)),)

    # Cover exact dyadic ratios and perturb the denominator in either
    # direction to ensure that a rounded ratio cannot pass as exact.
    t = inputs[64, "atan"][0]
    powers = np.resize([-985, -499, -100, 0, 100, 499, 780, 1023], len(t))
    exponents = np.frexp(t)[1]
    powers = np.clip(powers, -1021 - exponents, 1023 - exponents)
    scale = np.ldexp(np.ones_like(t), powers)
    numerator = t * scale
    if not np.array_equal(numerator / scale, t):
        raise ArithmeticError("scaling changed a dyadic ratio")
    inputs[64, "atan2"] = (np.tile(numerator, 3),
                           np.concatenate((scale, np.nextafter(scale, 0.), np.nextafter(scale, np.inf))))
    # For atan, rounding 1+|x| decides whether the first 1/64 cell
    # applies. Its transition is 64 binary64 steps below x=1/64.
    seam = neighbors([2.**-6 - 2.**-53], np.float64)
    extra = np.concatenate((seam, rng.uniform(2.**-7, 2.**-6, 4096)))
    inputs[64, "atan"] = (np.concatenate((t, extra, -extra)),)
    return inputs


def power_domains(rng, n):
    # Mix near-unit bases, gradual underflow, ordinary and large products.
    x = rng.uniform(.5, 2., n)
    x[::2] = 1 + rng.uniform(-1/128, 1/128, len(x[::2]))
    for name in ("log", "log2", "log10"):
        yield name, x
    yield "log1p", x - 1
    for name in ("exp", "exp2", "expm1"):
        scale = 1. if name == "exp2" else math.log(2.)
        values = rng.uniform(-54 if name == "expm1" else -1075, 1024, n)*scale
        values[::2] = rng.uniform(-.02, .02, len(values[::2]))
        yield name, values
    base = x.copy()
    base[base == 1.] = 1. + 2.**-52
    y = rng.uniform(-1075., 1024., n) / np.log2(base)
    y[1::2] = rng.uniform(-8., 8., len(y[1::2]))
    yield "pow", base, y


def power_edges():
    """Exact powers, half-ULP corrections, seams and neighboring doubles."""
    with g.context(precision=256):
        ln2 = g.log(g.mpfr(2))
        e = [float(k*ln2) for k in (-1075, -1074, -1022, 1024)]
        first = [float(g.log1p(g.mpfr(x))/ln2) for x in (2.**-53, -2.**-54)]
    groups = {
        "exp": [2.**-53, -2.**-54, *e],
        "exp2": [*first, -1075., -1074., -1022., 1024.],
        "expm1": [2.**-52, -2.**-53, float(-54*ln2), *e[-1:]],
        "log1p": [2.**-53, -2.**-52, -1., -2.**-8, 2.**-8],
        "log": [1., 2.**-1022, float.fromhex("0x1.fdf3a692dbc29p-1")],
        "log2": [1., 2.**-1022, float.fromhex("0x1.017e7e289cbeep+0")],
        "log10": [1., 2.**-1022, 10., 1.e22],
    }
    inputs = {(64, name): (neighbors(centers, np.float64),) for name, centers in groups.items()}
    # 3^34, 5^23 and 262143^3 all have a 54-bit odd significand.
    pairs = [(3., 34.), (25., 11.5), (262143., 3.), (-262143., 3.),
             (3*2.**-215, 5.), (-3*2.**-215, 5.), (2., -1075.), (4., -537.5),
             (2., -1022.), (2., 1024.), (1.+2.**-52, 2.**61), (1.-2.**-53, 2.**62)]
    pairs = [(x, t) for x, y in pairs for t in neighbors([y], np.float64)]
    inputs[64, "pow"] = tuple(np.array(v) for v in zip(*pairs, strict=True))
    return inputs


def extended_domains(rng, n):
    x = rng.uniform(-8., 8., n)
    y = rng.uniform(-8., 8., n)
    yield "hypot", x, y
    yield "cbrt", x
    for name in ("sinh", "cosh", "tanh", "asinh"):
        yield name, x
    yield "acosh", 1 + abs(x)
    yield "atanh", x/8


def check(path, samples, count, seed, focused=False, trig=False, power=False, extended=False):
    inputs = {}
    formats = [(64, np.float64)] if focused or trig or power else [(32, np.float32), (64, np.float64)]
    generate = power_domains if power else trig_domains if trig else focused_domains if focused else domains
    if extended:
        generate = extended_domains
    for bits, dtype in formats:
        rng = np.random.default_rng([seed, bits])
        for name, *values in generate(rng, samples):
            args = tuple(a.astype(dtype) for a in values)
            inputs[bits, name] = closest(name, args, bits, count)

    return compare_cases(path, inputs)


def compare_cases(path, inputs):
    rows = []
    for key, outputs in evaluate(path, inputs).items():
        bits, name = key
        row = dict(bits=bits, op=name, count=len(inputs[key][0]), retries=0, max_precision=0,
                   batch_differences=0, radix=0, std=0, batch=0, max_ulp=0, first_error=None)
        for args, values in zip(zip(*inputs[key], strict=True), outputs.T, strict=True):
            ref, precision = certified(name, args, bits)
            row["retries"] += int(precision > 64)
            row["max_precision"] = max(row["max_precision"], precision)
            row["batch_differences"] += int(not same(values[0], values[2]))
            for label, value in zip(("radix", "std", "batch"), values, strict=True):
                if same(value, ref):
                    continue
                row[label] += 1
                if label != "std":
                    if not all(map(math.isfinite, (value, ref))) or value == ref == 0:
                        raise ArithmeticError(f"{name}{args}: {value} differs from {ref}")
                    row["max_ulp"] = max(row["max_ulp"], ulps(value, ref, bits))
                    if not row["first_error"]:
                        row["first_error"] = [float(x).hex() for x in args]
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=8192)
    parser.add_argument("--keep", type=int, default=32)
    parser.add_argument("--seed", type=int, default=1701)
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--focused", action="store_true",
                       help="target binary64 logarithms and the scalar angle-table interval")
    scope.add_argument("--trig", action="store_true",
                       help="target the seven binary64 circular and inverse functions")
    scope.add_argument("--edges", action="store_true",
                       help="run fixed binary64 trig midpoint and subnormal cases")
    scope.add_argument("--origin", action="store_true",
                       help="check binary64 rounding transitions around the origin")
    scope.add_argument("--power", action="store_true", help="target exp, log and pow in binary64")
    scope.add_argument("--power-edges", action="store_true", help="check fixed power and log cases")
    scope.add_argument("--extended", action="store_true", help="target hypot, cbrt and six hyperbolic functions")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    fixed = args.edges or args.power_edges or args.origin
    if not fixed and not 0 < args.keep <= args.samples:
        parser.error("require 0 < keep <= samples")
    if fixed:
        inputs = origin_edges() if args.origin else power_edges() if args.power_edges else trig_edges()
        rows = compare_cases(args.native, inputs)
    else:
        rows = check(args.native, args.samples, args.keep, args.seed, args.focused, args.trig, args.power,
                     args.extended)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        report = dict(mpfr=g.mpfr_version(), focused=args.focused, trig=args.trig,
                      edges=args.edges, origin=args.origin, power=args.power, power_edges=args.power_edges,
                      extended=args.extended, results=rows)
        if not fixed:
            report.update(samples=args.samples, keep=args.keep, seed=args.seed)
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for key in ("count", "retries", "radix", "std", "batch", "batch_differences"):
        print(key, sum(row[key] for row in rows))
    # Require exact agreement for targeted adaptive rounding cases.
    if any(row["max_ulp"] > 1 or row["batch_differences"] or
           ((args.trig or args.power or args.extended or fixed) and (row["radix"] or row["batch"])) for row in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
