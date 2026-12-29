"""Scan binary32 unary functions and resolve disagreements and near ties with MPFR.

A stride of one visits every finite binary32 input in each real domain.
Only flagged cases are certified. Agreement with binary64 libm elsewhere
is a differential test, not a proof of correct rounding.
"""

import argparse
import json
import math
from pathlib import Path
import struct
import subprocess

import gmpy2 as g

from accuracy.rounding import certified, same


OPS = ("sqrt", "cbrt", "exp", "exp2", "expm1", "log", "log2", "log10", "log1p",
       "sin", "cos", "tan", "asin", "acos", "atan", "sinpi", "cospi",
       "sinh", "cosh", "tanh", "asinh", "acosh", "atanh")


def domain_size(op):
    finite = 0x7f800000
    unit = 0x3f800000
    if op in ("sqrt", "log", "log2", "log10"):
        return finite + 1
    if op in ("asin", "acos", "atanh"):
        return 2 * (unit + 1)
    if op == "acosh":
        return finite - unit
    if op == "log1p":
        return finite + unit + 1
    return 2 * finite


def turn(op, x, bits=32):
    cosine = op == "cospi"
    k = round(abs(x))
    t = abs(x) - k
    if t == 0:
        return (-1. if k & 1 else 1.) if cosine else math.copysign(0., x)
    negative = bool(k & 1) ^ (not cosine and ((x < 0) ^ (t < 0)))
    if abs(t) == .5:
        if cosine:
            return 0.
        return -1. if negative else 1.
    # On (0,pi/2) the sine is increasing and the cosine is decreasing.
    for precision in (96, 192, 384, 768):
        bounds = []
        for direction in (g.RoundDown, g.RoundUp):
            reverse = g.RoundUp if direction == g.RoundDown else g.RoundDown
            with g.context(precision=precision, round=reverse if cosine else direction):
                argument = g.const_pi() * g.mpfr(abs(t))
            with g.context(precision=precision, round=direction):
                v = g.cos(argument) if cosine else g.sin(argument)
            with g.ieee(bits):
                bounds.append(float(+v))
        if same(*bounds):
            return -bounds[0] if negative else bounds[0]
    raise ArithmeticError(f"unresolved {op}({x.hex()})")


def decode(word):
    return struct.unpack("<f", struct.pack("<I", int(word, 16)))[0]


def sweep(native, op, stride):
    result = subprocess.run([native, op, str(stride)], check=True, stdout=subprocess.PIPE, text=True)
    header, *rows = result.stdout.splitlines()
    size, count = map(int, header.split())
    if size != (domain_size(op) + stride - 1) // stride or count != len(rows):
        raise ValueError(f"incomplete scan of {op}")
    misses = {"scalar": 0, "array": 0, "screen": 0}
    examples = []
    screen_misses = []
    for row in rows:
        word, *values = row.split()
        x = decode(word)
        ref = turn(op, x) if op in ("sinpi", "cospi") else certified(op, [x], 32)[0]
        for name, raw in zip(misses, values, strict=True):
            if not same(decode(raw), ref):
                misses[name] += 1
                if name == "screen":
                    screen_misses.append(word)
                elif len(examples) < 12:
                    examples.append(dict(input=word, path=name, received=raw, expected=ref.hex()))
    return dict(op=op, inputs=size, mpfr=count, misses=misses, examples=examples,
                screen_misses=screen_misses)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, required=True, help="path to radix_sweep32")
    parser.add_argument("--stride", type=int, default=65521, help="use 1 for the full domain")
    parser.add_argument("--ops", nargs="+", choices=OPS, default=OPS)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    if not 1 <= args.stride < 2**32:
        parser.error("stride must fit in a positive unsigned 32-bit integer")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
    report = dict(stride=args.stride, mpfr_version=g.mpfr_version(), rows=[])
    failed = False
    for op in args.ops:
        row = sweep(args.native, op, args.stride)
        print(op, row["inputs"], row["mpfr"], row["misses"], flush=True)
        report["rows"].append(row)
        if args.json:
            args.json.write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
        if row["examples"]:
            print(row["examples"], flush=True)
            failed = True
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
