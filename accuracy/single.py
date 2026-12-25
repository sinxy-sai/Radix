"""Check the binary32 small-argument kernels through the native scalar and array APIs."""

import argparse
from pathlib import Path

import numpy as np

from accuracy.check import neighbors
from accuracy.rounding import certified, same
from benchmarks.compare import evaluate


def inputs(n, seed):
    # All representable inputs to the three near-one kernels, plus both
    # neighboring floats at the switches. The spacing doubles at one.
    grid = np.arange(0x3f800000 - 16385, 0x3f800000 + 8194, dtype="u4").view("f")
    for name in ("log", "log2", "log10"):
        yield name, grid
    rng = np.random.default_rng(seed)
    for radius, tiny, names in ((2**-10, 2**-25, ("expm1", "log1p")),
                                (2**-5, 2**-16, ("sin", "tan", "asin", "atan"))):
        edges = neighbors([0., -0., tiny, -tiny, radius, -radius, 2**-126, -2**-126], np.float32)
        uniform = rng.uniform(-radius, radius, n).astype("f")
        small = np.ldexp(rng.uniform(-1., 1., n), rng.integers(-149, -5, n)).astype("f")
        for name in names:
            yield name, np.concatenate((edges, uniform, small))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--samples", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=1604)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("samples must be positive")
    samples = {(32, name): [x] for name, x in inputs(args.samples, args.seed)}
    result = evaluate(args.native, samples)
    base = evaluate(args.baseline, samples) if args.baseline else None
    failures = 0
    for key, (values,) in samples.items():
        scalar, _, array = result[key]
        errors = 0
        for x, a, b in zip(values, scalar, array, strict=True):
            target = certified(key[1], [x], 32)[0]
            if not same(a, target) or not same(b, target):
                if not errors:
                    print(key[1], "first mismatch", float(x).hex(), a, b, target)
                errors += 1
        changes = ""
        if base is not None:
            count = np.count_nonzero(base[key][0].view("u4") != scalar.view("u4"))
            changes = f" baseline_changes={count}"
        print(f"{key[1]:6} samples={len(values)} mismatches={errors}{changes}")
        failures += errors
    return int(failures != 0)


if __name__ == "__main__":
    raise SystemExit(main())
