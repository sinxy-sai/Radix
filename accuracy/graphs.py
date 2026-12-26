"""Compare typed graphs bit for bit between two installed Radix builds.

Run --save with the reference wheel and --check with the candidate, on
the same host with the same device order. A snapshot is a regression
oracle only. MPFR and MPC independently check mathematical accuracy.
"""
import argparse
from pathlib import Path

import numpy as np

from radix import __version__, gpu, linalg, tensor
from radix._expression import Expression, OPS


def evaluate(device, rng, batch):
    results = {}
    for dtype in ("f4", "c8", "f8", "c16"):
        if device != "cpu" and not device.fp64 and dtype in ("f8", "c16"):
            continue
        is_complex = dtype.startswith("c")
        data = [rng.uniform(.08, .95, 257).astype(dtype) for _ in range(3)]
        if is_complex:
            for x in data:
                x.imag = rng.uniform(-.8, .8, len(x))
        data[0][:6] = [0., -0., 1., .5, -1., -.5]
        graphs = {}
        for op, (arity, domain, rule) in OPS.items():
            if domain == ("real" if is_complex else "complex"):
                continue
            if device != "cpu" and op == "divide" and dtype == "f4" and not device.accurate_divide:
                continue
            args = data[:arity]
            if rule == "logical":
                if dtype != "f4":
                    continue
                args = [x > .5 for x in args]
            elif rule == "select":
                args[0] = data[0].real > .5
            elif rule == "scale":
                args[1] = rng.integers(-140, 140, len(data[0]), dtype="i4")
            graphs[f"{dtype}_{op}"] = Expression(op, *args)
        keys = list(graphs)
        for i in range(0, len(keys), batch):
            names = keys[i:i+batch]
            if batch == 1:
                results[names[0]] = tensor.evaluate(graphs[names[0]], device=device)
            else:
                values = tensor.evaluate(tuple(graphs[k] for k in names), device=device)
                results.update(zip(names, values))
        a, b, _ = data
        if not is_complex:
            results[f"{dtype}_product"] = tensor.matmul(a[:240].reshape(12, 20),
                                                         b[:240].reshape(20, 12), device=device)
            dot = linalg.dot(np.tile(a, 33), np.tile(b, 33), device=device)
            results[f"{dtype}_dot"] = np.asarray(dot, dtype=dtype)
        results[f"{dtype}_sum"] = np.asarray(tensor.sum(a, device=device), dtype=dtype)
    return results


def compare(path, results):
    with np.load(path, allow_pickle=False) as reference:
        if names := set(reference.files) ^ results.keys():
            raise AssertionError(f"{path}: different operations {sorted(names)}")
        for name, array in results.items():
            old = reference[name]
            if old.shape != array.shape or old.dtype != array.dtype:
                raise AssertionError(f"{path}: different shape or dtype for {name}")
            if old.tobytes() != array.tobytes():
                raise AssertionError(f"{path}: different bits for {name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--save", type=Path)
    mode.add_argument("--check", type=Path)
    parser.add_argument("--batch", type=int, choices=(1, 10), default=1)
    args = parser.parse_args()
    rng = np.random.default_rng(205)
    devices = ("cpu", *gpu.devices())
    directory = args.save or args.check
    if args.save:
        directory.mkdir(parents=True, exist_ok=True)
    elif len(list(directory.glob("graph-*.npz"))) != len(devices):
        parser.error("different number of device entries")
    for d in devices:
        name = "cpu" if d == "cpu" else str(d.index)
        path = directory / f"graph-{name}.npz"
        rows = evaluate(d, rng, args.batch)
        if args.save:
            np.savez(path, **rows)
        else:
            compare(path, rows)
        print(__version__, d, len(rows), "arrays,", sum(v.size for v in rows.values()), "results", flush=True)
