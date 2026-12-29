"""Check real and complex results component by component, including signed zero.

Use --save with the baseline installation and --compare with the new one.
MPFR and MPC supply the rounding targets for both. The snapshot only measures
whether a component moved closer to, or farther from, that target.
"""
import argparse
import csv
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from radix import arithmetic as ar, complex as cx, core, elementary as el, gpu, tensor
from . import complex_inputs, real_inputs


def bits(z):
    return np.ascontiguousarray(z).view(f"u{z.real.itemsize}")


def distance(x, target):
    # Adjacent magnitudes have adjacent ranks. The two zeros also
    # have distinct ranks, so a wrong branch-cut sign is visible.
    def rank(z):
        word = bits(z)
        sign = 1 << (word.itemsize * 8 - 1)
        return np.where(word >= sign, ~word, word | sign)

    actual, expected = rank(x), rank(target)
    d = np.maximum(actual, expected) - np.minimum(actual, expected)
    # NaN payloads and signs can differ across devices. The position
    # of every NaN still matters, as do the signs of both zero values.
    def nan(z):
        return np.isnan(np.ascontiguousarray(z).view(z.real.dtype))

    d[nan(x) & nan(target)] = 0
    return d


def executions(fn, args, family, devices, name):
    with core.execution(simd="scalar"):
        scalar = fn(*args)
    planned = tensor.plan(fn(*(tensor.lazy(a) for a in args)), device="cpu")()
    yield family, fn(*args), scalar, planned
    for device in devices:
        if args[0].real.itemsize == 8 and not device.fp64:
            continue
        if name == "divide" and args[0].dtype == np.float32 and not device.accurate_divide:
            continue
        resident = [tensor.lazy(gpu.asarray(a, device=device)) for a in args]
        plan = tensor.plan(fn(*resident), device=device)
        label = f"{device.backend}{device.index}_{family}"
        yield label, fn(*args, device=device), scalar, plan().numpy()


def results(count, snapshot, before, devices, only, domain):
    complex_values = domain == "complex"
    types = (np.complex64, np.complex128) if complex_values else (np.float32, np.float64)
    inputs = complex_inputs if complex_values else real_inputs
    for dtype in types:
        for group, name, args, target in inputs.cases(dtype, count, only):
            if complex_values:
                module = el if name in ("atan2", "hypot") else cx
            else:
                module = ar if name in real_inputs.ARITHMETIC else el
            fn = getattr(module, name)
            for family, output, scalar, planned in executions(fn, args, group, devices, name):
                key = f"{dtype.__name__}_{family}_{name}"
                for actual in (output, scalar, planned):
                    if actual.dtype != target.dtype or actual.shape != target.shape:
                        raise AssertionError((key, actual.dtype, actual.shape))
                error = distance(output, target)
                row = [dtype.__name__, family, name, error.size, np.count_nonzero(error),
                       int(error.max()), np.count_nonzero(distance(output, scalar)),
                       np.count_nonzero(distance(output, planned))]
                if before is not None or snapshot is not None:
                    # Save each input once, including the two operands of pow.
                    for i, arg in enumerate(args):
                        label = f"{dtype.__name__}_{group}_{name}_input{i}"
                        if before is not None:
                            np.testing.assert_array_equal(before[label], bits(arg), err_msg=key)
                        else:
                            snapshot[label] = bits(arg)
                if before is not None:
                    previous = before[key]
                    if previous.dtype != target.dtype or previous.shape != target.shape:
                        raise ValueError(f"Incompatible snapshot for {key}")
                    old = distance(previous, target)
                    row.extend([np.count_nonzero(old), np.count_nonzero(error < old), np.count_nonzero(error > old)])
                if snapshot is not None:
                    snapshot[key] = output
                yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=4096)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--strict", action="store_true", help="fail on any component or execution path mismatch")
    parser.add_argument("--domain", choices=("real", "complex"), required=True)
    location = parser.add_mutually_exclusive_group()
    location.add_argument("--devices", action="store_true", help="check direct and resident plans on each GPU")
    location.add_argument("--device-index", type=int, nargs="+", help="restrict checks to these GPUs")
    parser.add_argument("--only", choices=("arithmetic", "elementary", "polar"), help="restrict the operation family")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--save", type=Path)
    group.add_argument("--compare", type=Path)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("samples must be positive")
    if args.only == "polar" and args.domain != "complex":
        parser.error("the polar comparison combines complex and real inputs, use --domain complex")
    devices = tuple(gpu.devices()) if args.devices or args.device_index else ()
    if args.device_index:
        devices = tuple(d for d in devices if d.index in args.device_index)
        if set(args.device_index) != {d.index for d in devices}:
            parser.error("requested device unavailable")
    if args.devices and not devices:
        parser.error("no GPU device is available")
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    snapshot = {} if args.save else None
    columns = ["dtype", "family", "function", "components", "inexact", "max_steps", "scalar_changes", "plan_changes"]
    if args.compare:
        columns.extend(["baseline_inexact", "improved", "worse"])
    archive = np.load(args.compare, allow_pickle=False) if args.compare else nullcontext()
    failed = False
    with archive as before, args.csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        for row in results(args.samples, snapshot, before, devices, args.only, args.domain):
            failed |= any(row[4:8])
            writer.writerow(row)
            print(*row, flush=True)
    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        with args.save.open("wb") as f:
            np.savez(f, **snapshot)
    if failed and args.strict:
        raise SystemExit("component or execution path mismatch")


if __name__ == "__main__":
    main()
