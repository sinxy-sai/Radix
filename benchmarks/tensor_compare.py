"""Tensor cases for core_compare and synchronized GPU measurements.

Run with python -m benchmarks.tensor_compare --csv output.csv. The same
inputs are used by benchmarks.core_compare --layouts tensor. Resident
arithmetic includes graph creation, allocation, enqueue and device finish.
"""

import argparse
import csv
from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter_ns


def inputs(np, dtype):
    rng = np.random.default_rng(1615)
    return [rng.uniform(.125, .875, (1024, 1024)).astype(dtype) for _ in range(3)]


def multiply_add(x, y, z):
    return x*y + z


def chain(x, y, z):
    return (x-y)*(x+y) + z


def tensor_cases(radix, np):
    c, ar = getattr(radix, "tensor", radix.core), radix.arithmetic
    legacy = not hasattr(c, "lazy")
    for dtype in (np.float32, np.float64):
        x, y, z = inputs(np, dtype)
        bits = x.itemsize*8

        def key(name):
            return "tensor", name, bits, x.size

        for fn in (multiply_add, chain):
            if legacy:
                invoke = (partial(ar.multiply_add, x, y, z) if fn is multiply_add else
                          lambda: ar.multiply_add(ar.subtract(x, y), ar.add(x, y), z))
            else:
                invoke = lambda: fn(c.lazy(x), y, z).eval()
            yield key(fn.__name__), invoke, partial(fn, x, y, z)
        whole = (lambda: dtype(radix.linalg.sum(x.ravel()))) if legacy else partial(c.sum, x)
        yield key("sum_all"), whole, partial(np.sum, x)
        for axis in (0, 1):
            if legacy:
                invoke = lambda: np.array([radix.linalg.sum(row) for row in (x if axis else x.T)], dtype=dtype)
            else:
                invoke = partial(c.sum, x, axis)
            yield key(f"sum_axis{axis}"), invoke, partial(np.sum, x, axis)
        cube = x.reshape(16, 64, 1024)
        yield (key("sum_axes02"), None if legacy else partial(c.sum, cube, (0,2)),
               partial(np.sum, cube, (0,2)))
        # Products stay near one to avoid measuring overflow or underflow.
        for name in ("mean", "prod", "min", "max", "norm"):
            data = x if name != "prod" else 1 + (x - dtype(.5))*dtype(.01)
            other = np.linalg.norm if name == "norm" else getattr(np, name)
            yield (key(name), None if legacy else partial(getattr(c, name), data, axis=1),
                   partial(other, data, axis=1))
        t = x.ravel()[:65536] + 1j*y.ravel()[:65536]
        u = z.ravel()[:65536] + 1j*x.ravel()[:65536]
        for name in ("add", "subtract", "multiply", "divide", "conj", "sqrt", "exp", "sin", "cos",
                     "log", "abs", "angle", "dot", "vdot", "matmul"):
            if name == "matmul":
                args = (t[:4096].reshape(64,64), u[:4096].reshape(64,64))
            elif name in ("add", "subtract", "multiply", "divide", "dot", "vdot"):
                args = (t, u)
            else:
                args = (t,)
            yield (("complex", name, bits*2, 64 if name == "matmul" else len(t)),
                   None if legacy else partial(getattr(radix.complex, name), *args),
                   partial(getattr(np, name), *args))


def measure(fn, rounds):
    fn()
    times = []
    for _ in range(rounds):
        start = perf_counter_ns()
        value = fn()
        times.append(perf_counter_ns() - start)
        del value
    center = median(times)
    return center, median(abs(t - center) for t in times)/center


def gpu_rows(rounds):
    import numpy as np
    from radix import core, gpu, tensor

    for device in gpu.devices():
        print(device, flush=True)
        for dtype in (np.float32, np.float64):
            if dtype == np.float64 and not device.fp64:
                continue
            host = inputs(np, dtype)
            resident = [gpu.asarray(a, device=device.index) for a in host]
            target = f"gpu:{device.index}"
            for name in ("multiply_add", "chain", "sum_axis0", "sum_axis1", "sum_all"):
                if name.startswith("sum"):
                    if not device.fp64:
                        continue
                    axis = {"sum_axis0": 0, "sum_axis1": 1, "sum_all": None}[name]
                    expected = tensor.sum(host[0], axis, device="cpu")
                    run = partial(resident[0].sum, axis)
                    transfer = partial(tensor.sum, host[0], axis, device=target)
                    np.testing.assert_array_equal(run(), expected)
                else:
                    fn = multiply_add if name == "multiply_add" else chain
                    expected = fn(*host)

                    def run():
                        out = fn(*resident).eval()
                        gpu.synchronize(device.index)
                        return out

                    def transfer():
                        return fn(tensor.lazy(host[0]), *host[1:]).eval(device=target)

                    np.testing.assert_array_equal(run().numpy(), expected)
                np.testing.assert_array_equal(transfer(), expected)
                row = [device.name, name, host[0].itemsize*8, host[0].size,
                       *measure(run, rounds), *measure(transfer, rounds)]
                print(row, flush=True)
                yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=21)
    parser.add_argument("--csv", type=Path, required=True)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("positive round count required")
    with args.csv.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["device", "op", "bits", "n", "resident_ns", "resident_relative_mad",
                         "roundtrip_ns", "roundtrip_relative_mad"])
        writer.writerows(gpu_rows(args.rounds))


if __name__ == "__main__":
    main()
