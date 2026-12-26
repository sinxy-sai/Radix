"""Alternate cached and uncached, synchronized resident operations."""

import argparse
import csv
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np

from radix import gpu, linalg


def measure(device, fn):
    limit = gpu.pool_info(device).limit_bytes
    samples = {False: [], True: []}
    hits = {False: 0, True: 0}
    try:
        expected = fn()
        if isinstance(expected, gpu.Array):
            expected = expected.numpy()
        for index in range(8):
            for enabled in ((True, False) if index % 2 else (False, True)):
                gpu.clear_cache(device)
                gpu.set_cache_limit(limit if enabled else 0, device)
                result = fn()
                np.testing.assert_array_equal(result.numpy() if isinstance(result, gpu.Array) else result, expected)
                del result
                before = gpu.pool_info(device).hits
                for _ in range(5):
                    start = perf_counter_ns()
                    result = fn()
                    gpu.synchronize(device)
                    del result
                    samples[enabled].append(perf_counter_ns() - start)
                hits[enabled] += gpu.pool_info(device).hits - before
    finally:
        gpu.set_cache_limit(limit, device)
    assert hits[False] == 0
    return median(samples[False])/1000, median(samples[True])/1000, hits[True]


def run(device):
    rng = np.random.default_rng(18)
    a, b = (gpu.asarray(rng.random(1 << 20, dtype=np.float32), device=device) for _ in range(2))
    x, y = (gpu.asarray(rng.random((128,128), dtype=np.float32), device=device) for _ in range(2))
    for op, fn in (("add", lambda: (a+b).eval()), ("dot", lambda: linalg.dot(a,b)),
                   ("matmul", lambda: x @ y)):
        yield (device.index, device.backend, device.name, op, *measure(device, fn))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, action="append")
    parser.add_argument("--csv", type=Path, required=True)
    args = parser.parse_args()
    with args.csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("index","backend","device","op","disabled_us","enabled_us","hits_in_40_calls"))
        for d in gpu.devices():
            if not args.device or d.index in args.device:
                for row in run(d):
                    writer.writerow(row)
                    print(*row, flush=True)


if __name__ == "__main__":
    main()
