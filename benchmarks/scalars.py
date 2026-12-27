"""Compare Python float calls on varying inputs with math, builtins and operators."""

import argparse
import csv
import math
from pathlib import Path
from random import Random
from statistics import geometric_mean, median
from timeit import Timer

from .dispatch import ARITHMETIC, BINARY, BUILTINS, ELEMENTARY


INFIX = {"add": "x + y", "subtract": "x - y", "multiply": "x * y", "divide": "x / y"}
UNITS = {"asin", "acos", "atanh"}
POSITIVE = {"sqrt", "log", "log2", "log10", "pow"}
EXTRA = "cbrt hypot sinh cosh tanh asinh acosh atanh copysign nextafter ieee_remainder".split()


def case(name, size, seed):
    """Return actual Python floats, with input generation outside both timers."""
    from radix import arithmetic, elementary

    module = arithmetic if hasattr(arithmetic, name) else elementary
    fn = getattr(module, name)
    reference = BUILTINS.get(name) or getattr(math, "remainder" if name == "ieee_remainder" else name)
    rng = Random(f"{seed}:{name}")
    lo, hi = (-8., 8.)
    if name in UNITS:
        lo, hi = -.999, .999
    elif name in POSITIVE:
        lo, hi = .125, 8.
    elif name == "log1p":
        lo = -.875
    elif name == "acosh":
        lo = 1.
    data = [rng.uniform(lo, hi) for _ in range(size)]
    binary = name in BINARY or name in ("hypot", "copysign", "nextafter", "ieee_remainder")
    if binary:
        if name in ("divide", "fmod", "ieee_remainder"):
            data = [(x, rng.uniform(.125, 4.)) for x in data]
        else:
            data = [(x, rng.uniform(-4., 4.)) for x in data]
    if name == "round" and any(abs(math.modf(x)[0]) == .5 for x in data):
        raise ValueError("rounding ties have different semantics, choose a new seed")
    symbols = "x, y" if binary else "x"
    call = f"fn({symbols})"
    expression = INFIX.get(name, call)
    source = expression if name in INFIX else f"{reference.__module__}.{reference.__name__}"

    def timer(function, statement):
        return Timer(f"for {symbols} in values: {statement}", setup="fn = target; values = batch",
                     globals={"target": function, "batch": data})

    # A cross-check of the benchmark, independent of the MPFR accuracy tests.
    differences = 0
    for item in data:
        args = item if binary else (item,)
        value, expected = fn(*args), reference(*args)
        if not math.isfinite(value) or abs(value - expected) > 4 * math.ulp(expected):
            raise ArithmeticError((name, item, value, expected))
        differences += value != expected
    return source, differences, timer(fn, call), timer(reference, expression)


def measure(timers, size, rounds, ms):
    counts = []
    for timer in timers:
        count = 1
        timer.timeit(1)
        while timer.timeit(count) * 1000 < ms:
            count *= 2
        counts.append(count)
    for k in range(rounds):
        ns = [0., 0.]
        for i in ((0, 1) if k % 2 == 0 else (1, 0)):
            ns[i] = timers[i].timeit(counts[i]) * 1e9 / (size * counts[i])
        yield ns[0], ns[1], ns[1] / ns[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--size", type=int, default=4096)
    parser.add_argument("--rounds", type=int, default=11)
    parser.add_argument("--ms", type=float, default=4.)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if min(args.rounds, args.size) < 1 or not math.isfinite(args.ms) or args.ms <= 0:
        parser.error("size, rounds and ms must be positive")
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    groups = {"arithmetic": [op for op in ARITHMETIC if op != "multiply_add"],
              "elementary": ELEMENTARY, "extended": EXTRA}
    with args.csv.open("w", encoding="utf8", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["group", "op", "reference", "size", "rounds", "seed", "different",
                         "radix_ns", "python_ns", "python_over_radix", "min_ratio", "max_ratio"])
        for group, names in groups.items():
            ratios = []
            for op in names:
                if op in ("cbrt", "exp2") and not hasattr(math, op):
                    continue
                ref, count, *timers = case(op, args.size, args.seed)
                results = list(measure(timers, args.size, args.rounds, args.ms))
                left, right, scores = zip(*results)
                writer.writerow([group, op, ref, args.size, args.rounds, args.seed, count,
                                 median(left), median(right), median(scores), min(scores), max(scores)])
                ratios.append(median(scores))
            print(group, f"{sum(x > 1 for x in ratios)}/{len(ratios)}",
                  f"geometric mean {geometric_mean(ratios):.3f}x")


if __name__ == "__main__":
    main()
