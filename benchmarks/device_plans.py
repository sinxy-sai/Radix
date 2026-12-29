"""Measure warmed, bound CPU and GPU plans, with or without host transfers."""

import argparse
import csv
import statistics
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from radix import complex as cx, core, elementary as el, gpu, tensor


COMPLEX_BINARY = ("multiply", "divide", "pow")
REAL_BINARY = ("pow", "hypot", "atan2")
COMPLEX_UNARY = (
    "sqrt", "log", "log2", "log10", "log1p", "exp", "exp2", "expm1",
    "sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh", "tanh", "asinh", "acosh", "atanh",
)


REAL_UNARY = COMPLEX_UNARY + ("cbrt", "sinpi", "cospi")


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


def elementary_cases(device, mode, n, operations, pairs):
    """Keep both operands and the result on the selected device when resident."""
    for bits in (32, 64):
        if bits == 64 and mode != "cpu" and not device.fp64:
            continue
        rng = np.random.default_rng(4503)
        if pairs:
            parts = rng.uniform(-2., 2., (2, n, n, 2)).astype(f"f{bits//8}")
            a, b = parts.view(f"c{bits//4}").reshape(2, n, n)
            module, binary, label = cx, COMPLEX_BINARY, f"complex{2*bits}"
        else:
            a, b = rng.uniform(.125, .875, (2, n, n)).astype(f"f{bits//8}")
            module, binary, label = el, REAL_BINARY, f"float{bits}"

        def argument(values):
            return tensor.lazy(gpu.asarray(values, device=device) if mode == "resident" else values)

        x, y = argument(a), argument(b)
        for name in operations:
            op = getattr(module, name)
            if name in binary:
                expr, reference = op(x, y), op(a, b)
            elif name == "acosh" and not pairs:
                positive = a + 1
                expr, reference = op(argument(positive)), op(positive)
            else:
                expr, reference = op(x), op(a)
            yield f"{label}_{name}", tensor.plan(expr, device=device), reference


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
    selection = p.add_mutually_exclusive_group()
    selection.add_argument("--real", nargs="*", metavar="OP",
                           help="measure real elementary functions, defaulting to exp, log, sin and pow")
    selection.add_argument("--complex", nargs="*", metavar="OP",
                   help="measure complex operations, defaulting to multiply and divide")
    p.add_argument("--modes", choices=("cpu", "resident", "host"), nargs="+", default=["resident"],
                   help="CPU arrays, GPU-resident buffers, or GPU computation on host arrays")
    opt = p.parse_args()
    if min(opt.rounds, opt.batch, *opt.sizes) < 1:
        p.error("positive sizes, batch size and round count required")
    if opt.real is not None:
        opt.real = list(dict.fromkeys(opt.real or ("exp", "log", "sin", "pow")))
        unknown = set(opt.real) - set(REAL_UNARY + REAL_BINARY)
        if unknown:
            p.error("unknown real operation " + ", ".join(sorted(unknown)))
    if opt.complex is not None:
        opt.complex = list(dict.fromkeys(opt.complex or ("multiply", "divide")))
        unknown = set(opt.complex) - set(COMPLEX_UNARY + COMPLEX_BINARY)
        if unknown:
            p.error("unknown complex operation " + ", ".join(sorted(unknown)))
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
                ops = opt.complex or opt.real
                workload = (elementary_cases(device, mode, n, ops, opt.complex is not None)
                            if ops else cases(device, mode, n))
                for name, plan, expected in workload:
                    row = time_plan(device, mode, plan, expected, opt.rounds, opt.batch)
                    writer.writerow((index, backend, label, n, name, opt.rounds, opt.batch, *row,
                                     mode, core.thread_limit()))
                    output.flush()
                    print(mode, index, backend, n, name, row[0], "ns")


if __name__ == "__main__":
    main()
