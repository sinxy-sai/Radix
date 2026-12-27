"""Check elementwise broadcasts, output aliases and thread partitions bit for bit."""
import argparse
import csv
import itertools
from pathlib import Path

import numpy as np

from radix import arithmetic, complex as cx, core, elementary
from radix._expression import FRONTENDS, MULTI, OPS, PRODUCTS


def samples(dtype, n, seed):
    rng = np.random.default_rng([seed, n, dtype.itemsize])
    real = np.empty(0, dtype).real.dtype
    f = np.finfo(real)
    width = 2 if dtype.kind == "c" else 1
    data = rng.uniform(-.99, .99, (3, n*width)).astype(real)
    edges = np.array([0., -0., 1., -1., f.tiny, -f.tiny, f.max, -f.max,
                      f.smallest_subnormal, -f.smallest_subnormal, np.inf, -np.inf, np.nan], real)
    for i, row in enumerate(data):
        raw = row[3::19]
        raw[:] = np.frombuffer(rng.bytes(raw.nbytes), dtype=real)
        row[::29] = np.resize(np.roll(edges, i*3), row[::29].shape)
    return tuple(data.view(dtype)), rng.integers(-1200, 1200, n, dtype=np.int32)


def cases(values, exponent):
    if values[0].dtype.kind == "c":
        shared = [n for n, (api, _, _) in FRONTENDS.items()
                  if api == "arithmetic" and OPS[n][1] == "both"]
        groups = ((cx, cx.__all__), (arithmetic, shared))
    else:
        groups = ((arithmetic, arithmetic.__all__), (elementary, elementary.__all__))
    for module, names in groups:
        for name in names:
            if name in PRODUCTS or name in ("BigInt", "FixedPoint"):
                continue
            op = "ldexp" if name == "scalbn" else MULTI.get(name, (name,))[0]
            arity, _, kind = OPS[op]
            args = values[:arity]
            if kind == "scale":
                args = values[0], exponent
            elif kind == "select":
                args = values[0].real > 0, *values[1:]
            elif kind == "logical":
                args = tuple(v.real > 0 for v in args)
            yield f"{module.__name__}.{name}", getattr(module, name), args


def outputs(result):
    return result if isinstance(result, tuple) else (result,)


def compare(actual, expected, context):
    count = 0
    for index, (a, b) in enumerate(zip(outputs(actual), expected, strict=True)):
        if a.dtype != b.dtype or a.shape != b.shape:
            raise AssertionError((context, index, a.dtype, b.dtype, a.shape, b.shape))
        if a.dtype.kind == "c":
            a, b = a.view(a.real.dtype), b.view(b.real.dtype)
        if a.dtype.kind == "f":
            uint = np.dtype(f"u{a.itemsize}")
            bad = (a.view(uint) != b.view(uint)) & ~(np.isnan(a) & np.isnan(b))
        else:
            bad = a != b
        if bad.any():
            i = int(np.argmax(bad))
            raise ArithmeticError((context, index, "component", i, a[i], b[i]))
        count += a.size
    return count


def check(fn, args, simd, threads, grain, context):
    with core.execution(simd=simd, threads=1):
        reference = outputs(fn(*args))
    with core.execution(simd=simd, threads=threads, grain=grain):
        count = compare(fn(*args), reference, context)
        for i, src in enumerate(args):
            for j, dst in enumerate(reference):
                if src.shape != dst.shape or src.dtype != dst.dtype:
                    continue
                targets = tuple(src.copy() if k == j else np.empty_like(v) for k, v in enumerate(reference))
                inputs = (*args[:i], targets[j], *args[i+1:])
                actual = fn(*inputs, out=targets if len(targets) > 1 else targets[0])
                if any(a is not b for a, b in zip(outputs(actual), targets, strict=True)):
                    raise AssertionError((context, "did not return out", i, j))
                count += compare(actual, reference, (*context, "alias", i, j))
    return count


def verify(dtype, n, simd, threads, grain, seed):
    checked = 0
    with np.errstate(all="ignore"), core.execution(device="cpu"):
        for name, fn, args in cases(*samples(dtype, n, seed)):
            # Vary one broadcast operand at a time, including the mask.
            for pos in range(-1, len(args) if len(args) > 1 else 0):
                inputs = tuple(v[-1:] if i == pos else v for i, v in enumerate(args))
                key = (name, dtype.name, n, simd, "broadcast", pos)
                checked += check(fn, inputs, simd, threads, grain, key)
    return checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", default=[4101, 32891, 131079])
    parser.add_argument("--simd", nargs="+", choices=("auto", "avx2", "scalar"), default=["auto", "avx2", "scalar"])
    types = ("float32", "float64", "complex64", "complex128")
    parser.add_argument("--dtypes", nargs="+", choices=types, default=types)
    parser.add_argument("--seed", type=int, default=27532)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--grain", type=int, default=1021)
    parser.add_argument("--csv", type=Path, required=True)
    options = parser.parse_args()
    if min(options.sizes) < 2 or options.threads < 2 or options.grain < 1 or options.seed < 0:
        parser.error("sizes and threads must be at least 2, grain positive and seed nonnegative")
    options.csv.parent.mkdir(parents=True, exist_ok=True)
    with options.csv.open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(("dtype", "n", "simd", "threads", "grain", "seed", "components"))
        rows = itertools.product(options.simd, options.dtypes, options.sizes)
        total = 0
        for simd, dtype, n in rows:
            count = verify(np.dtype(dtype), n, simd, options.threads, options.grain, options.seed)
            writer.writerow((dtype, n, simd, options.threads, options.grain, options.seed, count))
            out.flush()
            total += count
            print(simd, dtype, n, count, flush=True)
        print("components checked", total)


if __name__ == "__main__":
    main()
