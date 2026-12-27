"""Time the public Python API. Run once per installation in a fresh process."""

import argparse
import csv
import math
import operator
from pathlib import Path
from random import Random
from statistics import median
import sys
from timeit import Timer

import numpy as np


NAMES = dict(asin="arcsin", acos="arccos", atan="arctan", atan2="arctan2", pow="power", round="rint")
BINARY = {"add", "subtract", "multiply", "divide", "fmod", "atan2", "pow"}
BUILTINS = dict(add=operator.add, subtract=operator.sub, multiply=operator.mul,
                divide=operator.truediv, abs=abs, round=round)


# Keep the comparison cohort fixed across independently installed versions.
ARITHMETIC = "abs trunc floor ceil round add subtract multiply divide fmod multiply_add".split()
ELEMENTARY = "sqrt exp expm1 exp2 log log1p log2 log10 sin cos tan asin acos atan pow atan2".split()


def cases(radix):
    for module, names in ((radix.arithmetic, ARITHMETIC), (radix.elementary, ELEMENTARY)):
        for op in names:
            for kind, dtype, n in [("python", float, 0)] + [
                ("numpy" if size == 0 else "array", t, size)
                for t in (np.float32, np.float64) for size in (0, 1, 16, 64)
            ]:
                symbols = "x,y,z" if op == "multiply_add" else "x,y" if op in BINARY else "x"
                args = {key: np.full(n, v, dtype) if n else dtype(v)
                        for key, v in zip("xyz", (.625, .375, .71875))}
                tests = {"radix": (getattr(module, op), f"fn({symbols})")}
                if op == "multiply_add":
                    tests["numpy"] = (None, "np.add(np.multiply(x,y),z)")
                    if dtype is float:
                        tests["python"] = (None, "x*y+z")
                else:
                    tests["numpy"] = (getattr(np, NAMES.get(op, op)), f"fn({symbols})")
                    if dtype is float:
                        tests["python"] = (BUILTINS.get(op) or getattr(math, op), f"fn({symbols})")
                if n:
                    args["out"] = np.empty(n, dtype)
                    tests["radix_out"] = (getattr(module, op), f"fn({symbols},out=out)")
                    if op != "multiply_add":
                        tests["numpy_out"] = (tests["numpy"][0], f"fn({symbols},out=out)")
                yield (op, kind, np.dtype(dtype).itemsize*8, n), args, tests


def measure(args, tests, rng, repeats):
    timers, counts, samples = {}, {}, {}
    for tag, (fn, expr) in tests.items():
        timer = Timer(expr, globals=dict(args, np=np, fn=fn))
        timer.timeit(5)
        count = 64
        while count < 65536 and timer.timeit(count) < .0004:
            count *= 2
        timers[tag], counts[tag], samples[tag] = timer, count, []
    for _ in range(repeats):
        for tag in rng.sample(list(timers), len(timers)):
            samples[tag].append(timers[tag].timeit(counts[tag])*1e9/counts[tag])
    for tag, ns in samples.items():
        yield tag, counts[tag], median(ns), *ns


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, help="isolated directory containing radix/ and its extension")
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=11)
    args = parser.parse_args()
    if args.package:
        sys.meta_path[:] = [f for f in sys.meta_path if "ScikitBuild" not in type(f).__name__]
        sys.path.insert(0, str(args.package.resolve()))
    import radix
    if args.package and not Path(radix._core.__file__).resolve().is_relative_to(args.package.resolve()):
        raise RuntimeError("wrong Radix extension")
    rng = Random(2026)
    print(radix.__version__, radix._core.__file__, np.__version__)
    with args.csv.open("w", encoding="utf8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["version", "op", "kind", "bits", "length", "library", "calls", "median_ns",
                         *(f"ns_{i}" for i in range(args.repeats))])
        for case, data, tests in cases(radix):
            for timing in measure(data, tests, rng, args.repeats):
                writer.writerow([radix.__version__, *case, *timing])


if __name__ == "__main__":
    main()
