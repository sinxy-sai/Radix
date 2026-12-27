"""Alternate independent Radix builds and NumPy, timing only the public call.

Pass --baseline a directory containing a saved radix/ package with its own
extension. The installed package is the candidate. No two timers run at once.
"""

import argparse
from functools import partial
from hashlib import blake2b
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from timeit import Timer

UNARY = "abs trunc floor ceil round sqrt exp exp2 expm1 log log2 log10 log1p sin cos tan asin acos atan".split()
BINARY = "add subtract multiply divide fmod pow atan2".split()
ALIASES = dict(round="rint", pow="power", atan="arctan", asin="arcsin", acos="arccos", atan2="arctan2")
LAYOUTS = ("scalar", "short", "short_out", "array", "out", "large", "reverse", "transpose",
           "outer", "row_out", "strided_out", "core", "linalg", "numbers")


def storage(np, shape, dtype, slot):
    # Reproduce each stream's offset within a 4 KiB page in both processes.
    # Different offsets prevent accidental same-page-offset store/load stalls.
    count = int(np.prod(shape))
    item = np.dtype(dtype).itemsize
    raw = np.empty(count * item + 4096, dtype=np.uint8)
    start = (slot * 320 - raw.ctypes.data) % 4096
    return raw[start:start + count * item].view(dtype).reshape(shape)


def array_cases(radix, np, layouts, old):
    # The same deterministic data are generated in both processes, outside the timer.
    for layout in LAYOUTS:
        if layout not in layouts or layout in ("core", "linalg", "numbers"):
            continue
        for dtype in (np.float32, np.float64):
            rng = np.random.default_rng(1514)
            bits = np.dtype(dtype).itemsize * 8
            slots = iter(range(3))

            def make(shape):
                a = storage(np, shape, dtype, next(slots))
                a[...] = rng.uniform(.075, .98, shape)
                a[a == .5] = dtype(.49)  # no half ties (different round contracts)
                return a

            if layout == "scalar":
                x, y, z = map(dtype, (.75, .325, .125))
            elif layout in ("outer", "row_out"):
                x = make((512, 1) if layout == "outer" else (512, 512))
                y, z = make((512,)), make((1, 512))
            elif layout in ("transpose", "strided_out"):
                x, y, z = (make((257, 256)).T for _ in range(3))
            elif layout == "reverse":
                x, y, z = (make(65536)[::-1] for _ in range(3))
            else:
                n = 16 if layout.startswith("short") else 262144 if layout == "large" else 4096
                x, y, z = (make(n) for _ in range(3))
            shape = np.broadcast_shapes(np.shape(x), np.shape(y))
            reuse = layout.endswith("out")
            dst = storage(np, shape, dtype, 3)
            ref = storage(np, shape, dtype, 3)
            if layout == "strided_out":
                dst, ref = (storage(np, (256, 514), dtype, 3)[:, ::-2] for _ in range(2))
            names = ([] if layout in ("outer", "row_out") else UNARY) + BINARY + ["multiply_add"]
            for name in names:
                fn = getattr(radix.arithmetic, name, None) or getattr(radix.elementary, name)
                args = (x,) if name in UNARY else (x, y) if name in BINARY else (x, y, z)
                invoke = partial(fn, *args, **({"out": dst} if reuse else {}))
                if layout == "strided_out" and old and not hasattr(radix.core, "execution"):
                    invoke = None
                if name == "multiply_add":
                    # Use two ufuncs: round the product, then add. Reuse the
                    # result buffer for both passes when its shape permits it.
                    if reuse and np.broadcast_shapes(np.shape(x), np.shape(y)) == shape:
                        other = lambda: np.add(np.multiply(x, y, out=ref), z, out=ref)
                    else:
                        other = lambda: np.add(np.multiply(x, y), z)
                else:
                    ufunc = getattr(np, ALIASES.get(name, name))
                    other = partial(ufunc, *args, **({"out": ref} if reuse else {}))
                yield (layout, name, bits, int(np.prod(shape))), invoke, other


def supplemental_cases(radix, np, layouts):
    if "metadata" in layouts:
        shapes = ((512, 1, 4), (1, 128, 1))
        shape_fn = getattr(radix.core, "broadcast_shape", None)
        type_fn = getattr(radix.core, "result_type", None)
        yield (("metadata", "broadcast_shape", "shape", len(shapes)),
               partial(shape_fn, *shapes) if shape_fn else None, partial(np.broadcast_shapes, *shapes))
        for dtype in (np.float32, np.float64):
            bits = np.dtype(dtype).itemsize * 8
            yield (("metadata", "result_type", bits, 2),
                   partial(type_fn, dtype, np.float32) if type_fn else None,
                   partial(np.result_type, dtype, np.float32))
            yield (("metadata", "finfo", bits, 1), partial(radix.core.finfo, dtype), partial(np.finfo, dtype))
    if "retained" in layouts:
        # The entire batch is live until the timer drops the returned tuple.
        # A single spare block cannot cover all eight allocations.
        for key, fn, other in array_cases(radix, np, ["large"], False):
            _, op, bits, n = key
            if op in ("add", "sin", "log", "multiply_add"):
                yield (("retained", op, bits, n), lambda: tuple(fn() for _ in range(8)),
                       lambda: tuple(other() for _ in range(8)))


def cases(radix, np, layouts, old):
    yield from array_cases(radix, np, layouts, old)
    yield from supplemental_cases(radix, np, layouts)
    if "tensor" in layouts:
        from .tensor_compare import tensor_cases
        yield from tensor_cases(radix, np)
    if "core" in layouts:
        for dtype in (np.float32, np.float64, np.complex64, np.complex128):
            for n in (16, 4096, 262144):
                for op in ("zeros", "empty", "ones", "full"):
                    args = (n, .375) if op == "full" else (n,)
                    fn = getattr(radix.core, op, None)
                    invoke = partial(fn, *args, dtype=dtype) if fn else None
                    yield ("core", op, np.dtype(dtype).name, n), invoke, partial(getattr(np, op), *args, dtype=dtype)
    if "linalg" in layouts:
        for dtype in (np.float32, np.float64):
            rng = np.random.default_rng(1547)
            for name in ("sum", "dot", "norm", "matvec", "matmul"):
                for n in ((64, 384) if name.startswith("mat") else (4096, 262144)):
                    x = storage(np, (n, n) if name.startswith("mat") else n, dtype, 0)
                    y = storage(np, (n, n) if name == "matmul" else n, dtype, 1)
                    x[...] = rng.uniform(.01, 1, x.shape)
                    y[...] = rng.uniform(.01, 1, y.shape)
                    inputs = (x,) if name in ("sum", "norm") else (x, y)
                    other = dict(norm=np.linalg.norm, matvec=np.matmul).get(name) or getattr(np, name)
                    key = ("linalg", name, x.itemsize * 8, n)
                    yield key, partial(getattr(radix.linalg, name), *inputs), partial(other, *inputs)
    if "numbers" in layouts:
        # NumPy has no corresponding arbitrary precision or binary fixed-point type.
        from .operations import numbers
        for kind, op, bits, n, fn, other in numbers():
            yield (kind, op, bits, n), fn, other


def verify(np, key, invoke, other, check=None):
    if invoke is None:
        return None
    layout, name, bits, _ = key
    actual = invoke()
    if layout == "metadata":
        expected = other()
        if name == "finfo":
            for attr in ("bits", "eps", "tiny", "max"):
                if getattr(actual, attr) != getattr(expected, attr):
                    raise ArithmeticError((key, attr))
        elif actual != expected:
            raise ArithmeticError(key)
        return str(expected)
    if layout in ("BigInt", "FixedPoint"):
        # numbers() checks equality before yielding.
        return str(other())
    result = np.asarray(actual)
    if layout == "core":
        if result.dtype != np.dtype(bits) or result.shape != (key[-1],):
            raise ValueError("invalid allocation")
        if name == "empty":
            return str((result.dtype, result.shape))
    expected = np.asarray(other())
    if result.shape != expected.shape:
        raise ValueError((key, result.shape, expected.shape))
    if layout in ("tensor", "complex"):
        tol = 5e-6 if bits == (64 if layout == "complex" else 32) else 1e-13
        np.testing.assert_allclose(result, expected, rtol=tol, atol=tol)
        if (check is not None and layout == "complex" and
                name in {"divide", "sqrt", "exp", "sin", "cos", "log", "abs", "angle"}):
            from accuracy.changes import complex_components
            check.update(complex_components(name, other.args, result))
        elif check is not None and layout == "tensor" and name == "norm":
            from accuracy.changes import norm_components
            check.update(norm_components(other.args[0], result))
    elif layout in ("core", "linalg"):
        np.testing.assert_allclose(result, expected, rtol=4e-6 if bits == 32 else 5e-14, atol=0)
    else:
        if layout != "scalar" and result.dtype != expected.dtype:
            raise TypeError((key, result.dtype, expected.dtype))
        np.testing.assert_array_max_ulp(result.astype(expected.dtype), expected, maxulp=4)
    return blake2b(result.tobytes(order="C"), digest_size=16).hexdigest()


def send(obj):
    print(json.dumps(obj, allow_nan=False), flush=True)


def worker(args):
    old = args.worker == "baseline"
    if old:
        sys.meta_path = [f for f in sys.meta_path if "ScikitBuild" not in type(f).__name__]
        sys.path.insert(0, str(args.baseline.resolve()))
    import numpy as np
    import radix
    from radix import _arrays
    if Path(radix._core.__file__).resolve().is_relative_to(args.baseline.resolve()) != old:
        raise ValueError("incorrect extension loaded")
    a = np.ones((1024, 1))
    b = np.ones((1, 1024))
    temps = sum(x.nbytes for x, y in zip(_arrays.binary(a, b), (a, b)) if not np.shares_memory(x, y))
    send(dict(radix=radix.__version__, numpy=np.__version__, python=sys.version.split()[0],
              backend=radix.core.backend, threads=radix.core.thread_limit(), input_copy_bytes=temps))
    rerun = None
    if args.retest:
        rerun = set()
        for path in args.retest:
            for row in json.loads(path.read_text(encoding="utf-8"))["results"]:
                times = row["median_ns"]
                if "baseline" in times and times["candidate"] > times["baseline"] * 1.1:
                    rerun.add(tuple(row[k] for k in ("layout", "op", "bits", "n")))
    for key, fn, ref in cases(radix, np, args.layouts, old):
        if args.ops and key[1] not in args.ops:
            continue
        if rerun is not None and key not in rerun:
            continue
        if sys.stdin.readline().strip() != "prepare":
            raise RuntimeError("worker protocol error")
        try:
            check = {} if args.check_precision else None
            digest = verify(np, key, fn, ref, check)
        except Exception as exc:
            raise RuntimeError(key) from exc
        send([key, digest, check])
        timers = {}
        for line in sys.stdin:
            command = line.strip()
            if command == "next":
                break
            if command not in timers:
                timer = Timer(ref if command == "ref" else fn)
                timer.timeit(3)
                count = max(1, min(100000, round(args.milliseconds * .001 * 7 / max(1e-9, timer.timeit(7)))))
                timers[command] = timer, count
            timer, count = timers[command]
            send(timer.timeit(count) * 1e9 / count)
    sys.stdin.readline()
    send(None)


def request(process, name):
    process.stdin.write(name + "\n")
    process.stdin.flush()
    if name != "next":
        line = process.stdout.readline()
        if not line:
            raise RuntimeError("benchmark worker exited unexpectedly")
        return json.loads(line)

def compare(args):
    env = os.environ.copy()
    for key in ("RADIX_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env[key] = str(args.threads)
    children = []
    rows = []
    try:
        for role in ("baseline", "candidate"):
            children.append(subprocess.Popen([sys.executable, "-B", "-m", "benchmarks.core_compare",
                                               *sys.argv[1:], "--worker", role], env=env, text=True,
                                              stdin=subprocess.PIPE, stdout=subprocess.PIPE))
        versions = [json.loads(p.stdout.readline()) for p in children]
        print(versions, flush=True)
        while True:
            setup = [request(p, "prepare") for p in children]
            if setup == [None, None]:
                break
            (key, old, before), (key2, new, after) = setup
            if key != key2 or new is None:
                raise ArithmeticError((key, key2, old, new))
            # Default to strict cross-version identity. When explicitly
            # requested, permit a change only if every new component
            # matches the independent reference, even those that had not changed.
            if after:
                if after["mismatches"] or (old is not None and not before):
                    raise ArithmeticError((key, before, after))
            elif old is not None and old != new:
                raise ArithmeticError((key, old, new))
            calls = {"candidate": (children[1], "time"), "reference": (children[1], "ref")}
            if old is not None:
                calls["baseline"] = children[0], "time"
            samples = {k: [] for k in calls}
            order = list(calls)
            for i in range(args.rounds):
                for k in order:
                    samples[k].append(request(*calls[k]))
                order = order[1:] + order[:1]
            times = {k: median(v) for k, v in samples.items()}
            rows.append(dict(layout=key[0], op=key[1], bits=key[2], n=key[3],
                             reference="Python" if key[0] in ("BigInt", "FixedPoint") else "NumPy",
                             digest=new, median_ns=times, samples_ns=samples))
            if after:
                rows[-1]["precision"] = dict(baseline=before, candidate=after, changed=old != new)
            for p in children:
                request(p, "next")
            if len(rows) % 50 == 0:
                print(len(rows), key, flush=True)
        for p in children:
            if p.wait():
                raise RuntimeError("worker failed")
    finally:
        for p in children:
            if p.poll() is None:
                p.kill()
            p.wait()
            p.stdin.close()
            p.stdout.close()
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(dict(versions=versions, rounds=args.rounds,
                                         milliseconds=args.milliseconds, results=rows),
                                    indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(len(rows), "validated cases", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--json", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--rounds", type=int, default=9)
    parser.add_argument("--milliseconds", type=float, default=1)
    parser.add_argument("--layouts", nargs="+", choices=(*LAYOUTS, "metadata", "retained", "tensor"), default=LAYOUTS)
    parser.add_argument("--ops", nargs="+", help="limit a run to the specified operations")
    parser.add_argument("--check-precision", action="store_true",
                        help="check complex functions and tensor norms against MPC / MPFR before timing")
    parser.add_argument("--retest", nargs="+", type=Path,
                        help="rerun cases over 10 percent slower than baseline in these JSON reports")
    parser.add_argument("--worker", choices=["baseline", "candidate"], help=argparse.SUPPRESS)
    args = parser.parse_args()
    if min(args.threads, args.rounds, args.milliseconds) <= 0:
        parser.error("timing parameters must be positive")
    if args.worker:
        worker(args)
    else:
        compare(args)


if __name__ == "__main__":
    main()
