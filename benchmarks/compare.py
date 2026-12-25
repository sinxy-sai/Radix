"""Run from the repository root with python -m benchmarks.compare --native ..."""

import argparse
import csv
import io
import json
import math
from pathlib import Path
import platform
import subprocess

import gmpy2 as g
import numpy as np

from accuracy.check import cases, REFERENCES, stress_cases, ulps


def score(outputs, args, name, bits):
    totals = [dict(max_ulp=0, finite=0, inexact=0, sum_ulp=0, special_errors=0,
                   worst_case="") for _ in outputs]
    for index, values in enumerate(zip(*args, strict=True)):
        ref = REFERENCES[name](*(g.mpfr(float(x)) for x in values))
        with g.ieee(bits):
            target = float(+ref)
        for column, row in zip(outputs, totals, strict=True):
            x = float(column[index])
            if not (math.isfinite(x) and math.isfinite(target)):
                row["special_errors"] += int(not (x == target or math.isnan(x) and math.isnan(target)))
                continue
            if target == x == 0 and math.copysign(1, target) != math.copysign(1, x):
                row["special_errors"] += 1
            distance = ulps(x, target, bits)
            row["finite"] += 1
            row["inexact"] += int(distance != 0)
            row["sum_ulp"] += distance
            if distance > row["max_ulp"]:
                row["max_ulp"] = distance
                row["worst_case"] = ", ".join(float(v).hex() for v in values)
    return totals


def evaluate(path, inputs):
    """Evaluate the same vectors through the scalar, std and batch entry points."""
    stream = io.BytesIO()
    for (bits, name), args in inputs.items():
        stream.write(f"{name} {bits} {len(args[0])}\n".encode())
        for a in (args[0], args[-1]):
            assert a.dtype == (np.float32 if bits == 32 else np.float64)
            stream.write(a.tobytes())
    result = subprocess.run([path, "--eval"], input=stream.getvalue(), stdout=subprocess.PIPE, check=True)
    offset = 0
    rows = {}
    for (bits, name), args in inputs.items():
        size = len(args[0])
        data = np.frombuffer(result.stdout, args[0].dtype, size * 3, offset).reshape(3, size)
        offset += data.nbytes
        rows[bits, name] = data
    if offset != len(result.stdout):
        raise ValueError("unexpected native output size")
    return rows


def accuracy(path, samples, seed, stress=False):
    inputs = {}
    formats = [(64, np.float64)] if stress else [(32, np.float32), (64, np.float64)]
    for bits, dtype in formats:
        rng = np.random.default_rng(seed if stress else [seed, bits])
        groups = stress_cases(rng, samples) if stress else cases(dtype, rng, samples)
        for name, *args in groups:
            # The version-independent --eval protocol covers the unary
            # and binary APIs. accuracy.check also validates multiply_add.
            if len(args) <= 2:
                inputs[bits, name] = args

    rows = {}
    for (bits, name), data in evaluate(path, inputs).items():
        args = inputs[bits, name]
        size = len(args[0])
        a, b, c = score(data, args, name, bits)
        same = (data[0] == data[2]) & (np.signbit(data[0]) == np.signbit(data[2]))
        same |= np.isnan(data[0]) & np.isnan(data[2])
        rows[bits, name] = dict(count=size, radix=a, std=b, batch=c,
                                batch_differences=int(np.count_nonzero(~same)))
    return rows


def compare(path, quick, samples, seed, stress=False):
    command = [path] + (["--quick"] if quick else [])
    raw = subprocess.run(command, check=True, capture_output=True, text=True)
    timing = list(csv.DictReader(io.StringIO(raw.stdout)))
    with g.context(precision=256, round=g.RoundToNearest), np.errstate(all="ignore"):
        rows = accuracy(path, samples, seed, stress)
    if stress:
        timing = [t for t in timing if (int(t["bits"]), t["op"]) in rows]
    for t in timing:
        row = rows[int(t["bits"]), t["op"]]
        values = {k: float(t[k]) for k in ("radix_ns", "std_ns", "radix_min", "std_min")}
        if min(values.values()) <= 0 or t["mode"] in row:
            raise ValueError(f"invalid timing {t}")
        values["ratio"] = values["radix_ns"] / values["std_ns"]
        row[t["mode"]] = values
    results = [dict(bits=bits, op=name, **row) for (bits, name), row in rows.items()]
    if len(timing) != len(rows) * 2 or not all("scalar" in r and "array" in r for r in results):
        raise ValueError("timing and accuracy cases differ")
    return dict(version=timing[0]["version"], compiler=timing[0]["compiler"], os=platform.platform(),
                backend=timing[0].get("backend", "scalar"), fma=timing[0].get("fma", "0") == "1",
                cpu=platform.processor(), mpfr=g.mpfr_version(), seed=seed, samples=samples, stress=stress,
                repeats=int(timing[0]["repeats"]), length=int(timing[0]["n"]), results=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--json", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--stress", action="store_true",
                        help="use the binary64 stress set for accuracy only, keeping timing inputs fixed")
    args = parser.parse_args()
    if args.samples <= 0 or args.seed < 0:
        parser.error("samples must be positive and seed nonnegative")
    report = compare(str(args.native.resolve()), args.quick, args.samples, args.seed, args.stress)
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("bits op         max ULP (Radix/std)  time ratio (scalar/array)")
    for r in report["results"]:
        print(f"{r['bits']:4} {r['op']:10} {r['radix']['max_ulp']:6}/{r['std']['max_ulp']:<6}"
              f"       {r['scalar']['ratio']:6.2f}/{r['array']['ratio']:<6.2f}")
    differences = sum(r["batch_differences"] for r in report["results"])
    print("samples", sum(r["count"] for r in report["results"]), "batch differences", differences)
    return int(differences != 0)


if __name__ == "__main__":
    raise SystemExit(main())
