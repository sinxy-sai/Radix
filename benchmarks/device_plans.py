"""Measure warmed, bound CPU and GPU plans, with or without host transfers."""

import argparse
import csv
import statistics
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from radix import core, gpu, tensor


def cases(device, mode, n):
    rng = np.random.default_rng(2103)
    data = rng.uniform(.25, 1, (n, n)).astype("f4")
    x, y = data, data.T.copy()
    if mode == "resident":
        x = gpu.asarray(x, device=device)
        y = gpu.asarray(y, device=device)
    a = tensor.lazy(x[:, ::-1])
    b = tensor.lazy(y)
    z = data[:, ::-1]
    yield "strided", tensor.plan(a*b + a, device=device), z*data.T + z
    yield "norm", tensor.plan(a.norm(1), device=device), np.linalg.norm(z, axis=1)
    yield "sum", tensor.plan(a.sum(1), device=device), z.sum(1)
    yield "matmul", tensor.plan(a @ b, device=device), z @ data.T


def time_plan(device, mode, plan, ref, rounds, batch):
    def check(result):
        if isinstance(result, gpu.Array) != (mode == "resident"):
            raise AssertionError("unexpected result location")
        actual = result.numpy() if mode == "resident" else result
        np.testing.assert_allclose(actual, ref, rtol=2e-5)

    for _ in range(2):
        check(plan())
    if mode != "cpu":
        gpu.synchronize(device)
        start = gpu.statistics(device)
    times = []
    for _ in range(rounds):
        t = perf_counter_ns()
        for _ in range(batch):
            result = plan()
        if mode != "cpu":
            gpu.synchronize(device)
        times.append((perf_counter_ns() - t) / batch)
    elapsed = round(statistics.median(times))
    if mode == "cpu":
        check(result)
        return elapsed, 0, 0, 0, 0
    # Exclude the verification download from the counters and from timing.
    end = gpu.statistics(device)
    check(result)
    if end.compilations != start.compilations:
        raise AssertionError("kernel compilation during timed calls")
    count = rounds*batch
    return (elapsed, (end.launches-start.launches)/count, (end.written_bytes-start.written_bytes)/count,
            (end.parameter_bytes-start.parameter_bytes)/count, (end.read_bytes-start.read_bytes)/count)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", type=Path, required=True)
    p.add_argument("--sizes", nargs="+", type=int, default=[64, 256])
    p.add_argument("--rounds", type=int, default=9)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--devices", type=int, nargs="+")
    p.add_argument("--modes", choices=("cpu", "resident", "host"), nargs="+", default=["resident"],
                   help="CPU arrays, GPU-resident buffers, or GPU computation on host arrays")
    opt = p.parse_args()
    if min(opt.rounds, opt.batch, *opt.sizes) < 1:
        p.error("positive sizes, batch size and round count required")
    targets = []
    for mode in dict.fromkeys(opt.modes):
        if mode == "cpu":
            targets.append((mode, "cpu", -1, "cpu", core.backend))
            continue
        devices = gpu.devices()
        if opt.devices and set(opt.devices) - {d.index for d in devices}:
            p.error("unknown device index")
        for d in devices:
            if not opt.devices or d.index in opt.devices:
                targets.append((mode, d, d.index, d.backend, d.name))
    opt.csv.parent.mkdir(parents=True, exist_ok=True)
    with opt.csv.open("w", encoding="utf8", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(("index", "backend", "device", "n", "op", "rounds", "batch",
                         "ns", "launches", "written_bytes", "parameter_bytes", "read_bytes", "mode", "threads"))
        for mode, device, index, backend, label in targets:
            for n in opt.sizes:
                for name, plan, expected in cases(device, mode, n):
                    row = time_plan(device, mode, plan, expected, opt.rounds, opt.batch)
                    writer.writerow((index, backend, label, n, name, opt.rounds, opt.batch, *row,
                                     mode, core.thread_limit()))
                    output.flush()
                    print(mode, index, backend, n, name, row[0], "ns")


if __name__ == "__main__":
    main()
