"""Search for rounding midpoints and certify the selected targets with MPFR."""

import argparse
import heapq
import json
import math
from pathlib import Path

import gmpy2 as g
import numpy as np

from accuracy.check import REFERENCES, ulps
from benchmarks.compare import evaluate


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


def check(path, samples, count, seed, focused=False):
    inputs = {}
    formats = [(64, np.float64)] if focused else [(32, np.float32), (64, np.float64)]
    generate = focused_domains if focused else domains
    for bits, dtype in formats:
        rng = np.random.default_rng([seed, bits])
        for name, *values in generate(rng, samples):
            args = tuple(a.astype(dtype) for a in values)
            inputs[bits, name] = closest(name, args, bits, count)

    rows = []
    for key, outputs in evaluate(path, inputs).items():
        bits, name = key
        row = dict(bits=bits, op=name, count=count, retries=0, max_precision=0,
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
    parser.add_argument("--focused", action="store_true",
                        help="target binary64 logarithms and the scalar angle-table interval")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    if not 0 < args.keep <= args.samples:
        parser.error("require 0 < keep <= samples")
    rows = check(args.native, args.samples, args.keep, args.seed, args.focused)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        report = dict(samples=args.samples, keep=args.keep, seed=args.seed, mpfr=g.mpfr_version(),
                      focused=args.focused, results=rows)
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for key in ("count", "retries", "radix", "std", "batch", "batch_differences"):
        print(key, sum(row[key] for row in rows))
    if any(row["max_ulp"] > 1 or row["batch_differences"] for row in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
