"""Certify changed native results against MPFR on the same inputs in two builds."""

import argparse
import json
from pathlib import Path

import gmpy2 as g
import numpy as np

from .check import cases, stress_cases, REFERENCES
from .rounding import certified, origin_edges, power_edges, same, trig_edges
from benchmarks.compare import evaluate


def inputs(samples, seed):
    """Keep one independent seed per format and preserve the native comparison cohort."""
    for bits, dtype in ((32, np.float32), (64, np.float64)):
        rng = np.random.default_rng([seed, bits])
        yield "normal", {(bits, op): args for op, *args in cases(dtype, rng, samples) if len(args) <= 2}
    yield "stress", {(64, op): args for op, *args in stress_cases(np.random.default_rng(seed), samples)}
    yield "trig_edges", trig_edges()
    yield "power_edges", power_edges()
    yield "origin", origin_edges()


def different(a, b):
    """Preserve the sign of a zero and ignore only the encoding of a NaN."""
    unsigned = np.dtype(f"u{a.itemsize}")
    return (a.view(unsigned) != b.view(unsigned)) & ~(np.isnan(a) & np.isnan(b))


def complex_components(name, inputs, result):
    """Compare the bounded tensor benchmark inputs directly at the target precision."""
    components = inputs[0].real.dtype
    expected_dtype = components if name in ("abs", "angle") else inputs[0].dtype
    if result.dtype != expected_dtype or result.shape != inputs[0].shape:
        raise ValueError((name, result.dtype, result.shape))
    # Do not run the transcendentals in a 24-bit MPC context. In
    # particular the real part of log near the unit circle can disagree
    # with 1/2 * log(x^2+y^2) evaluated with exact input squares.
    with g.context(precision=256):
        x = (g.mpc(complex(v)) for v in inputs[0])
        if name == "divide":
            values = [v / g.mpc(complex(w)) for v, w in zip(x, inputs[1], strict=True)]
        else:
            fn = {"abs": abs, "angle": g.phase}.get(name) or getattr(g, name)
            values = list(map(fn, x))
    with g.ieee(8 * components.itemsize):
        if expected_dtype.kind == "c":
            rounded = (complex(g.mpc(v)) for v in values)
        else:
            rounded = (float(g.mpfr(v)) for v in values)
        target = np.fromiter(rounded, dtype=expected_dtype, count=result.size)
    actual = np.ascontiguousarray(result).view(components)
    missed = different(actual, target.view(components))
    return dict(components=int(missed.size), mismatches=int(missed.sum()), mpc=g.mpc_version(), precision=256)


def norm_components(x, result):
    """Independent row norms for the bounded, positive tensor benchmark."""
    if result.dtype != x.dtype or result.shape != x.shape[:-1] or x.ndim != 2:
        raise ValueError((x.shape, x.dtype, result.shape, result.dtype))
    # The input lies in [1/8, 7/8]. The samples are multiples of
    # 2^-55, so integer squaring and summation lose no bits.
    units = np.ldexp(x, 55).astype(np.int64)
    if not np.array_equal(np.ldexp(units, -55), x):
        raise ValueError("row norm inputs exceed the comparison grid")
    with g.context(precision=256):
        sums = [g.mpfr(sum(int(v)**2 for v in row)) * g.exp2(-110) for row in units]
    with g.ieee(8 * x.itemsize):
        target = np.fromiter((float(g.sqrt(s)) for s in sums), dtype=x.dtype, count=len(x))
    missed = different(result, target)
    return dict(components=len(target), mismatches=int(missed.sum()), mpfr=g.mpfr_version(), precision=256)


def reference(op, args, bits):
    # On exact cancellation the sign of zero can depend on the direction.
    # Evaluate these primitive operations directly in the requested format.
    if op in {"add", "subtract", "multiply", "divide", "fmod"}:
        with g.ieee(bits):
            return float(REFERENCES[op](*(g.mpfr(x) for x in args)))
    return certified(op, args, bits)[0]


def inspect_changes(op, bits, args, before, after):
    # Native output rows are the scalar API, the toolchain's standard
    # library, and the public array API. The middle row is not an oracle.
    scalar = different(before[0], after[0])
    array = different(before[2], after[2])
    changed = np.flatnonzero(scalar | array)
    disagreement = different(after[0], after[2])
    failures = 0
    examples = []
    for i in changed:
        values = tuple(float(x[i]) for x in args)
        target = reference(op, values, bits)
        if same(float(after[0, i]), target) and same(float(after[2, i]), target):
            continue
        failures += 1
        if len(examples) < 3:
            examples.append(dict(inputs=[x.hex() for x in values], target=target.hex(),
                                 old=[float(before[j, i]).hex() for j in (0, 2)],
                                 new=[float(after[j, i]).hex() for j in (0, 2)]))
    return dict(op=op, bits=bits, count=len(args[0]), changed=len(changed),
                changed_scalar=int(scalar.sum()), changed_array=int(array.sum()),
                changed_inexact=failures, batch_differences=int(disagreement.sum()), examples=examples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, required=True, help="baseline radix_compare")
    parser.add_argument("--after", type=Path, required=True, help="candidate radix_compare")
    parser.add_argument("--samples", type=int, default=16384)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--json", type=Path, required=True)
    options = parser.parse_args()
    if options.samples <= 0 or options.seed < 0:
        parser.error("samples must be positive and seed must be nonnegative")
    if options.before.samefile(options.after):
        parser.error("supply two distinct executables")
    rows = []
    with np.errstate(all="ignore"):
        for group, batch in inputs(options.samples, options.seed):
            before = evaluate(options.before.resolve(), batch)
            after = evaluate(options.after.resolve(), batch)
            for (bits, op), args in batch.items():
                result = inspect_changes(op, bits, args, before[bits, op], after[bits, op])
                rows.append(dict(group=group, **result))
            del before, after
    report = dict(samples=options.samples, seed=options.seed, mpfr=g.mpfr_version(), results=rows)
    options.json.parent.mkdir(parents=True, exist_ok=True)
    options.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    totals = {key: sum(r[key] for r in rows) for key in
              ("count", "changed", "changed_scalar", "changed_array", "changed_inexact", "batch_differences")}
    print(" ".join(f"{key}={value}" for key, value in totals.items()))
    return int(bool(totals["changed_inexact"] or totals["batch_differences"]))


if __name__ == "__main__":
    raise SystemExit(main())
