"""Measure public Python calls and optionally collect the matching native benchmarks."""

import argparse
import csv
import io
import json
from pathlib import Path
import platform
import statistics
import subprocess
import time
from functools import partial

import numpy as np

import radix
from radix import arithmetic, core, elementary, linalg


def python_cases(dtype):
    n = 4096
    i = np.arange(n)
    a = ((i * 37) % 257 + 1).astype(dtype) / dtype(257)
    b = ((i * 79) % 251 - 125.5).astype(dtype) / dtype(64)
    wide = b * dtype(4)
    yield "zeros", n, partial(core.zeros, n, dtype)
    for name, fn, *args in [
        ("abs", arithmetic.abs, wide),
        ("trunc", arithmetic.trunc, wide),
        ("floor", arithmetic.floor, wide),
        ("ceil", arithmetic.ceil, wide),
        ("round", arithmetic.round, wide),
        ("add", arithmetic.add, wide, b),
        ("subtract", arithmetic.subtract, wide, b),
        ("multiply", arithmetic.multiply, wide, b),
        ("divide", arithmetic.divide, wide, b),
        ("fmod", arithmetic.fmod, wide, b),
        ("sqrt", elementary.sqrt, a),
        ("exp", elementary.exp, wide),
        ("expm1", elementary.expm1, wide),
        ("exp2", elementary.exp2, wide),
        ("log", elementary.log, a),
        ("log1p", elementary.log1p, a),
        ("log2", elementary.log2, a),
        ("log10", elementary.log10, a),
        ("sin", elementary.sin, wide),
        ("cos", elementary.cos, wide),
        ("tan", elementary.tan, wide),
        ("asin", elementary.asin, a),
        ("acos", elementary.acos, a),
        ("atan", elementary.atan, wide),
        ("pow", elementary.pow, a, b),
        ("atan2", elementary.atan2, wide, b),
    ]:
        values = [x[0] if dtype == np.float32 else float(x[0]) for x in args]
        yield name, 1, partial(fn, *values)
        yield name + "_array", n, partial(fn, *args)
    side = 64
    left, right = a.reshape(side, side), b.reshape(side, side)
    yield "sum", n, partial(linalg.sum, b)
    yield "dot", n, partial(linalg.dot, a, b)
    yield "norm", n, partial(linalg.norm, b)
    yield "matvec", side, partial(linalg.matvec, left, b[:side])
    yield "matmul", side, partial(linalg.matmul, left, right)


def measure(fn, quick):
    def batch(count):
        start = time.perf_counter_ns()
        for _ in range(count):
            fn()
        return time.perf_counter_ns() - start

    batch(3)
    repeats, target = (3, 1_000_000) if quick else (9, 8_000_000)
    count = 1
    while batch(count) < target and count < 2**22:
        count *= 2
    times = [batch(count) / count for _ in range(repeats)]
    return dict(iterations=count, repeats=repeats, min_ns=min(times), median_ns=statistics.median(times))


def native_cases(path, quick):
    command = [str(path.resolve())] + (["--quick"] if quick else [])
    data = subprocess.run(command, capture_output=True, check=True, text=True)
    for row in csv.DictReader(io.StringIO(data.stdout)):
        if row.pop("version") != radix.__version__:
            raise ValueError("Python package and benchmark executable versions differ")
        for field in ("bits", "n", "iterations", "repeats"):
            row[field] = int(row[field])
        for field in ("min_ns", "median_ns"):
            row[field] = float(row[field])
        yield dict(layer="C++", **row)


def key(row):
    return row["layer"], row["bits"], row["op"], row["n"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, help="path to the compiled radix_bench executable")
    parser.add_argument("--quick", action="store_true", help="smoke run with three short samples")
    parser.add_argument("--json", type=Path)
    parser.add_argument("--compare", type=Path, help="previous JSON on this machine")
    args = parser.parse_args()
    previous = {}
    if args.compare:
        prior = json.loads(args.compare.read_text(encoding="utf-8"))
        if prior["radix"] != radix.__version__:
            print("Radix versions differ. Check that the benchmark inputs are comparable.")
        if prior["quick"] != args.quick:
            parser.error("use the same --quick setting for both measurements")
        previous = {key(r): r["median_ns"] for r in prior["results"]}

    rows = list(native_cases(args.native, args.quick)) if args.native else []
    py_rows = []
    for bits, dtype in [(32, np.float32), (64, np.float64)]:
        for name, n, fn in python_cases(dtype):
            py_rows.append(dict(layer="Python", op=name, bits=bits, n=n, **measure(fn, args.quick)))
    if args.native and [key(r)[1:] for r in rows] != [key(r)[1:] for r in py_rows]:
        raise ValueError("Native and Python cases do not match")
    rows.extend(py_rows)
    print("layer   bits operation           N   median ns       min ns    calls/s  previous/current")
    for row in rows:
        ns = row["median_ns"]
        if not (0 < row["min_ns"] <= ns):
            raise ValueError(f"invalid timing for {key(row)}")
        row["calls_per_second"] = 1e9 / ns
        ratio = "-"
        if key(row) in previous:
            row["speedup"] = previous[key(row)] / ns
            ratio = f"{row['speedup']:.3f}x"
        print(f"{row['layer']:7} {row['bits']:4} {row['op']:15} {row['n']:5} {ns:11.1f}"
              f" {row['min_ns']:12.1f} {row['calls_per_second']:10.1f}  {ratio}")
    if args.json:
        report = dict(radix=radix.__version__, os=platform.platform(), cpu=platform.processor(),
                      python=platform.python_version(), numpy=np.__version__, quick=args.quick,
                      results=rows)
        args.json.parent.mkdir(exist_ok=True, parents=True)
        args.json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
