"""Compare finite binary32 device functions with the host and resolve differences with MPFR.

A stride of one visits the full real domain of each requested operation.
Bitwise agreement alone is a differential check, not a rounding proof.
"""
import argparse
import json
from pathlib import Path
import time

import gmpy2 as g
import numpy as np

from accuracy.rounding import certified, same
from accuracy.sweep32 import OPS, domain_size, turn
from radix import elementary as el, gpu


def intervals(name):
    finite, unit = 0x7f800000, 0x3f800000
    first, end, negative = 0, finite, finite
    if name in ("sqrt", "log", "log2", "log10"):
        negative = 1  # -0
    elif name in ("asin", "acos", "atanh"):
        end = negative = unit + 1
    elif name == "acosh":
        first, negative = unit, 0
    elif name == "log1p":
        negative = unit + 1
    return ((first, end), (0x80000000, 0x80000000 + negative))


def batches(name, stride, batch):
    # Keep a single stride across the sign boundary.
    skip = 0
    for first, end in intervals(name):
        first += skip
        for start in range(first, end, stride * batch):
            stop = min(start + stride * batch, end)
            yield np.arange(start, stop, stride, dtype=np.uint32).view(np.float32)
        skip = (first - end) % stride


def sweep(name, devices, stride, batch, audit):
    start = time.perf_counter()
    op = getattr(el, name)
    rows = [dict(device=d.index, backend=d.backend, op=name, inputs=0, different=0,
                 mpfr=0, host_misses=0, device_misses=0, examples=[]) for d in devices]
    for x in batches(name, stride, batch):
        y = op(x)
        for row, device in zip(rows, devices, strict=True):
            z = op(x, device=device)
            if y.dtype != x.dtype or y.shape != x.shape or z.dtype != x.dtype or z.shape != x.shape:
                raise TypeError(f"inconsistent shape or type for {name}")
            a, b = y.view(np.uint32), z.view(np.uint32)
            row["inputs"] += len(x)
            if np.array_equal(a, b):
                continue
            different = np.flatnonzero(a != b)
            row["different"] += len(different)
            for i in different[:audit - row["mpfr"]]:
                v = float(x[i])
                t = turn(name, v) if name in ("sinpi", "cospi") else certified(name, [v], 32)[0]
                row["mpfr"] += 1
                row["host_misses"] += int(not same(float(y[i]), t))
                row["device_misses"] += int(not same(float(z[i]), t))
                if len(row["examples"]) < 24:
                    row["examples"].append(dict(input=f"{int(x.view(np.uint32)[i]):08x}",
                                                host=float(y[i]).hex(), device=float(z[i]).hex(),
                                                expected=t.hex()))
    duration = time.perf_counter() - start
    for row in rows:
        if row["inputs"] != (domain_size(name) + stride - 1) // stride:
            raise ValueError(f"incomplete scan of {name}")
        print(name, row["device"], row["inputs"], row["different"], row["mpfr"],
              row["host_misses"], row["device_misses"], f"{duration:.3f}s", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", nargs="+", type=int)
    parser.add_argument("--ops", nargs="+", choices=OPS, default=OPS)
    parser.add_argument("--stride", type=int, default=65521)
    parser.add_argument("--batch", type=int, default=1 << 20)
    parser.add_argument("--audit", type=int, default=4096)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    if not 1 <= args.stride < 2**32 or args.batch < 1 or args.audit < 0:
        parser.error("invalid stride, batch size or audit budget")
    devices = [d for d in gpu.devices() if args.devices is None or d.index in args.devices]
    if not devices or (args.devices and set(args.devices) != {d.index for d in devices}):
        parser.error("requested devices unavailable")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
    report = dict(stride=args.stride, mpfr_version=g.mpfr_version(), rows=[])
    for name in args.ops:
        report["rows"].extend(sweep(name, devices, args.stride, args.batch, args.audit))
        if args.json:
            args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if any(r["different"] for r in report["rows"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
