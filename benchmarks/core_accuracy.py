"""Compare two native builds and NumPy on common MPFR inputs."""

import argparse
import json
from pathlib import Path

import gmpy2 as g
import numpy as np

from accuracy.check import cases
from .compare import evaluate, score
from .core_compare import ALIASES


def compare(baseline, candidate, samples, seed):
    inputs = {}
    for bits, dtype in ((32, np.float32), (64, np.float64)):
        rng = np.random.default_rng([seed, bits])
        for name, *args in cases(dtype, rng, samples):
            # --eval transports unary and binary inputs only. NumPy's rint
            # has a different tie rule, so report round for Radix alone.
            if len(args) <= 2:
                inputs[bits, name] = args
    old = evaluate(baseline, inputs)
    new = evaluate(candidate, inputs)
    for (bits, name), args in inputs.items():
        a, b = old[bits, name][2], new[bits, name][2]
        same = ((a == b) & (np.signbit(a) == np.signbit(b))) | (np.isnan(a) & np.isnan(b))
        columns = dict(baseline=a, candidate=b)
        if name != "round":
            columns["numpy"] = getattr(np, ALIASES.get(name, name))(*args)
        metrics = dict(zip(columns, score(columns.values(), args, name, bits), strict=True))
        yield dict(bits=bits, name=name, count=len(a), changed=int(np.count_nonzero(~same)), **metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--samples", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--json", type=Path, required=True)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("samples must be positive")
    with g.context(precision=256, round=g.RoundToNearest), np.errstate(all="ignore"):
        results = list(compare(args.baseline, args.candidate, args.samples, args.seed))
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(dict(numpy=np.__version__, mpfr=g.mpfr_version(), samples=args.samples,
                                         seed=args.seed, results=results), indent=2, allow_nan=False) + "\n",
                         encoding="utf-8")
    for label in ("baseline", "candidate", "numpy"):
        rows = [r for r in results if label in r]
        print(label, "n", sum(r["count"] for r in rows),
              "max_ulp", max(r[label]["max_ulp"] for r in rows),
              "inexact", sum(r[label]["inexact"] for r in rows),
              "special_errors", sum(r[label]["special_errors"] for r in rows))
    changed = sum(r["changed"] for r in results)
    print("changed", changed)
    if changed or any(r["candidate"]["special_errors"] or r["candidate"]["max_ulp"] > 1 for r in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
