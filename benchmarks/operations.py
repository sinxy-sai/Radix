"""Paired Python API timings for the non-linear-algebra operations."""

import argparse
from functools import partial
import json
import operator
from pathlib import Path
import random
from statistics import median
from time import perf_counter_ns

import numpy as np
import radix
from radix.arithmetic import BigInt, FixedPoint

from .run import python_cases


def measure(fn, count):
    start = perf_counter_ns()
    for _ in range(count):
        fn()
    return (perf_counter_ns() - start) / count


def paired(left, right, rng, repeats):
    samples = {"radix": [], "reference": []}
    calls = {"radix": left, "reference": right}
    counts = {}
    for name, fn in calls.items():
        measure(fn, 3)
        count = 1
        while measure(fn, count) * count < 2_000_000 and count < 2**20:
            count *= 2
        counts[name] = count
    for _ in range(repeats):
        for name in rng.sample(list(calls), 2):
            samples[name].append(measure(calls[name], counts[name]))
    times = {k: median(v) for k, v in samples.items()}
    return dict(iterations=counts, samples_ns=samples, median_ns=times,
                speedup=times["reference"] / times["radix"])


def arrays():
    names = dict(asin="arcsin", acos="arccos", atan="arctan", atan2="arctan2",
                 pow="power", round="rint")
    for dtype in (np.float32, np.float64):
        for name, n, fn in python_cases(dtype):
            if name != "zeros" and not name.endswith("_array"):
                continue
            op = name.removesuffix("_array")
            # No half-integers in the round input. NumPy breaks ties
            # to even while the Radix interface rounds away from zero.
            if op == "round" and np.any(np.abs(np.modf(fn.args[0])[0]) == 0.5):
                raise ValueError("round input includes ties")
            other = partial(getattr(np, names.get(op, op)), *fn.args)
            x, y = fn(), other()
            if x.dtype != y.dtype or x.shape != y.shape:
                raise ArithmeticError(op)
            np.testing.assert_array_max_ulp(x, y, maxulp=8)
            yield "array", op, np.dtype(dtype).itemsize * 8, n, fn, other


def checked(x):
    if not -(2**31) <= x < 2**31:
        raise OverflowError
    return x


def rounded(n, d):
    q, r = divmod(abs(n), abs(d))
    q += 2 * r >= abs(d)
    return checked(-q if (n < 0) != (d < 0) else q)


def numbers():
    rng = random.Random(2026)
    for bits in (256, 2048):
        a = -(rng.getrandbits(bits) | (1 << (bits - 1)))
        b = rng.getrandbits(bits // 2) | (1 << (bits // 2 - 1))
        x, y = BigInt(a), BigInt(b)
        for op in (operator.add, operator.sub, operator.mul, operator.floordiv,
                   operator.mod, divmod, operator.lt):
            fn, other = partial(op, x, y), partial(op, a, b)
            value = fn()
            if (tuple(map(int, value)) if op == divmod else int(value)) != other():
                raise ArithmeticError(op)
            yield "BigInt", op.__name__, bits, 1, fn, other

    a, b = -123457, 87011
    x, y = FixedPoint.from_raw(a, 16), FixedPoint.from_raw(b, 16)
    for name, fn, other in (
        ("add", lambda: x + y, lambda: checked(a + b)),
        ("sub", lambda: x - y, lambda: checked(a - b)),
        ("mul", lambda: x * y, lambda: rounded(a * b, 65536)),
        ("div", lambda: x / y, lambda: rounded(a * 65536, b)),
        ("rescale", lambda: x.rescale(8), lambda: rounded(a, 256)),
    ):
        if fn().raw != other():
            raise ArithmeticError(name)
        yield "FixedPoint", name, 32, 1, fn, other


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=11)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    order = random.Random(731)
    rows = []
    for group in (arrays, numbers):
        for kind, op, bits, n, fn, other in group():
            rows.append(dict(kind=kind, op=op, bits=bits, n=n,
                             **paired(fn, other, order, args.repeats)))
    args.json.parent.mkdir(exist_ok=True, parents=True)
    args.json.write_text(json.dumps(dict(radix=radix.__version__, numpy=np.__version__,
                                         repeats=args.repeats, results=rows),
                                    indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(len(rows), "matched cases")


if __name__ == "__main__":
    main()
