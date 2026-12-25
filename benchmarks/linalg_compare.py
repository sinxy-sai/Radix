"""Compare two installed Radix builds, Python APIs and direct CBLAS on the same inputs."""

import argparse
from contextlib import ExitStack
import ctypes as ct
import json
import os
from pathlib import Path
import platform
import random
from statistics import median
from time import perf_counter_ns, process_time_ns

OPS = ("sum", "dot", "norm", "matvec", "matmul")
BLAS = {"dot": "dot", "norm": "nrm2", "matvec": "gemv", "matmul": "gemm"}


def library(path):
    path = path.resolve()
    if os.name == "nt":
        handle = os.add_dll_directory(str(path.parent))
    module = ct.CDLL(str(path))
    if os.name == "nt":
        module.dll_directory = handle
    return module


def bridge(path, depth=False):
    module = library(path)
    fn = module.time_depth if depth else module.time_linalg
    fn.argtypes = [ct.c_int] * 3 + [ct.c_void_p] * 3 + [ct.c_int, ct.c_void_p, ct.c_int]
    fn.restype = ct.c_double
    return fn


def configure_blas(args):
    # The NumPy Windows wheel exports the SciPy-prefixed ILP64 ABI.
    openblas = library(args.openblas)
    openblas.scipy_openblas_set_num_threads64_(args.threads)
    config = openblas.scipy_openblas_get_config64_
    config.restype = ct.c_char_p
    core = openblas.scipy_openblas_get_corename64_
    core.restype = ct.c_char_p
    info = dict(openblas=config().decode(), core=core().decode(),
                openblas_threads=openblas.scipy_openblas_get_num_threads64_())
    if info["openblas_threads"] != args.threads or "USE64BITINT" not in info["openblas"]:
        raise ValueError(info)
    targets = {"openblas": (openblas, "scipy_cblas_{}64_", 64)}
    if args.mkl:
        mkl = library(args.mkl)
        mkl.MKL_Set_Dynamic(0)
        mkl.MKL_Set_Num_Threads(args.threads)
        buf = ct.create_string_buffer(512)
        mkl.MKL_Get_Version_String(buf, len(buf))
        info.update(mkl=buf.value.decode(), mkl_threads=mkl.MKL_Get_Max_Threads())
        if info["mkl_threads"] != args.threads:
            raise ValueError(info)
        targets["mkl"] = (mkl, "cblas_{}", 32)
    return targets, info


def python_time(fn, inputs):
    def measure(n):
        if not n:
            return fn(*inputs)
        start = perf_counter_ns()
        for _ in range(n):
            fn(*inputs)
        return (perf_counter_ns() - start) / n
    return measure


def native_time(driver, op, n, a, b, out, symbol=None, abi=0):
    kind = a.shape[0] if op == "depth" else OPS.index(op)
    args = (8 * a.itemsize, kind, n, a.ctypes.data, b.ctypes.data, out.ctypes.data)

    def measure(count):
        result = driver(*args, count, symbol, abi)
        if result < 0:
            raise RuntimeError("native timing failed")
        return result if count else out.copy()
    return measure


def inputs(np, op, n, dtype, seed, distribution="uniform"):
    if op == "depth":
        rng = np.random.default_rng(seed + n)
        return rng.standard_normal((128, n)), rng.standard_normal((n, 128)), np.empty((128, 128))
    rng = np.random.default_rng(seed + n + OPS.index(op))

    def generate(shape):
        if distribution in ("normal", "varying-normal"):
            return rng.standard_normal(shape).astype(dtype)
        if distribution == "positive":
            return rng.random(shape).astype(dtype)
        return rng.uniform(-1, 1, shape).astype(dtype)

    matrix = op in ("matvec", "matmul")
    a = generate((n, n) if matrix else n)
    b = generate((n, n) if op == "matmul" else n)
    if distribution == "scaled":
        a *= 2.**11
        b *= 2.**-11
    elif distribution in ("varying", "varying-normal"):
        a = np.ldexp(a, rng.integers(-8, 9, (n, 1)))
        b = np.ldexp(b, rng.integers(-8, 9, (1, n)))
    elif distribution == "outlier":
        a[-1, -1] = 2.**-60
    elif distribution == "asymmetric":
        for x, p in ((a, 10), (b, 29)):
            np.rint(x * (2.**p), out=x)
            x *= 2.**-p
    elif distribution == "grid":
        for x in (a, b):
            np.rint(x * 4096, out=x)
            x *= 2.**-12
    elif distribution in ("split", "blocks"):
        p, q = (15, 15) if distribution == "split" else (22, 23)
        for x, precision in ((a, p), (b, q)):
            np.trunc(x * (2.**precision), out=x)
            x *= 2.**-precision
    shape = (n, n) if op == "matmul" else (n,) if matrix else ()
    return a, b, np.empty(shape, dtype)


def compare(args, stack):
    # These must precede the first NumPy/Radix import in a fresh process.
    for variable in ("RADIX_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[variable] = str(args.threads)
    os.environ.update(MKL_DYNAMIC="FALSE", MKL_INTERFACE_LAYER="LP64",
                      OMP_WAIT_POLICY="PASSIVE", KMP_BLOCKTIME="0")
    import numpy as np
    import radix

    if radix.linalg.thread_limit() != args.threads:
        raise ValueError("Radix thread setting was not applied")
    prior_native = bridge(args.prior, args.depth) if args.prior else None
    older = bridge(args.older, args.depth) if args.older else None
    previous, current = bridge(args.baseline, args.depth), bridge(args.current, args.depth)
    targets, info = configure_blas(args)
    numpy_ops = dict(sum=np.sum, dot=np.dot, norm=np.linalg.norm, matvec=np.matmul, matmul=np.matmul)
    report = dict(radix=radix.__version__, numpy=np.__version__, backend=radix.core.backend,
                  baseline="dev11", candidate="dev12", gemm=radix.linalg.gemm_backend(),
                  fma=radix.core.fma_enabled, platform=platform.platform(), threads=args.threads,
                  seed=args.seed, repeats=args.repeats, batch_ms=args.batch_ms, blas=info,
                  inputs=args.distribution, results=[])
    # A preempted thread can take longer even if its kernel does less
    # work. Keep the raw Windows cycle counts as a single-thread diagnostic
    # only. Wall-clock timings remain the primary result on all platforms.
    cycles = None
    if os.name == "nt" and args.threads == 1:
        query = ct.windll.kernel32.QueryThreadCycleTime
        query.argtypes = [ct.c_void_p, ct.POINTER(ct.c_ulonglong)]
        thread = ct.windll.kernel32.GetCurrentThread
        thread.restype = ct.c_void_p
        current_thread = thread()
        counter = ct.c_ulonglong()

        def cycles():
            if not query(current_thread, ct.byref(counter)):
                raise ct.WinError()
            return counter.value

    order = random.Random(args.seed)
    sizes = [(op, n) for op in OPS[:3] for n in (4096, 1048576)]
    sizes += [("matvec", n) for n in (64, 1024)]
    sizes += [("matmul", n) for n in (64, 256, 512)]
    if args.large:
        sizes = [("matvec", 2048), ("matvec", 4096), ("matmul", 1024)]
    if args.short:
        sizes = [(op, n) for op in OPS[:3] for n in (4, 8, 16, 32, 64)]
        sizes += [(op, n) for op in OPS[3:] for n in (4, 8, 16, 32)]
    if args.gemm:
        sizes = [("matmul", n) for n in args.gemm]
    if args.depth:
        sizes = [("depth", k) for k in args.depth]
        if args.previous_python:
            from benchmarks.linalg_overhead import ask, start
            old, before = start(stack, args.previous_python, args.threads)
            if before != ["0.5.0.dev11", np.__version__, report["gemm"], args.threads]:
                raise ValueError(before)
            report["previous_python"] = before[0]
    if args.quick:
        sizes = [(op, 4096 if op in OPS[:3] else 64) for op in OPS]
    for dtype, prefix in [(np.float32, "s"), (np.float64, "d")]:
        if args.fp64 and dtype != np.float64:
            continue
        for op, n in sizes:
            a, b, out = inputs(np, op, n, dtype, args.seed, args.distribution)
            method = "matmul" if op == "depth" else op
            data = (a,) if op in ("sum", "norm") else (a, b)
            runners = dict(dev11=native_time(previous, op, n, a, b, out),
                           dev12=native_time(current, op, n, a, b, out),
                           python=python_time(getattr(radix.linalg, method), data),
                           numpy=python_time(numpy_ops[method], data))
            if prior_native is not None:
                report["prior"] = "dev10"
                runners["dev10"] = native_time(prior_native, op, n, a, b, out)
            if older is not None:
                report["older"] = "dev9"
                runners["dev9"] = native_time(older, op, n, a, b, out)
            if op == "depth" and args.previous_python:
                shape, fmt, raw = ask(old, [op, 64, n, args.seed])
                prior = np.frombuffer(bytes.fromhex(raw), dtype=fmt).reshape(shape)
                runners["dev11_python"] = lambda count: ask(old, count) if count else prior
            if method in BLAS:
                for name, (lib, pattern, abi) in targets.items():
                    symbol = getattr(lib, pattern.format(prefix + BLAS[method]))
                    runners[name] = native_time(current, op, n, a, b, out, symbol, abi)

            # Untimed full-output check. BLAS and NumPy use different precision policies.
            values = {name: np.asarray(fn(0), dtype=dtype) for name, fn in runners.items()}
            reference = values[report["baseline"]]
            deviations = {}
            for name, v in values.items():
                if v.shape != out.shape or not np.all(np.isfinite(v)):
                    raise ArithmeticError((name, op, n, v.shape))
                diff = float(np.max(np.abs(v.astype(float) - reference.astype(float))))
                deviations[name] = diff
                if name in (report["candidate"], "python", "dev11_python", report.get("older"),
                            report.get("prior")):
                    if op == "norm":
                        np.testing.assert_array_max_ulp(v, reference, maxulp=1)
                    elif v.tobytes() != reference.tobytes():
                        raise ArithmeticError((name, op, n, diff))
                elif diff > (1e-4 if prefix == "s" else 1e-11) * max(1., float(np.max(np.abs(reference)))):
                    raise ArithmeticError((name, op, n, diff))

            samples = {name: [] for name in runners}
            counts = {}
            for name, fn in runners.items():
                count = 1
                while fn(count) * count < args.batch_ms * 1e6 and count < 2**20:
                    count *= 2
                counts[name] = count
            names = list(runners)
            observe = method == "matmul" and n >= 256
            counts_cpu = {name: [] for name in names if name != "dev11_python"} if observe and cycles else {}
            start_ns, start_cpu = perf_counter_ns(), process_time_ns()
            for _ in range(args.repeats):
                order.shuffle(names)
                for name in names:
                    if name in counts_cpu:
                        before = cycles()
                    samples[name].append(runners[name](counts[name]))
                    if name in counts_cpu:
                        counts_cpu[name].append((cycles() - before) / counts[name])
            cpu_ns = process_time_ns() - start_cpu
            wall_ns = perf_counter_ns() - start_ns
            times = {name: median(seq) for name, seq in samples.items()}
            report["results"].append(dict(op=op, n=n, bits=8*a.itemsize, max_abs_diff=deviations,
                                          iterations=counts, samples_ns=samples, median_ns=times,
                                          thread_cycles=counts_cpu, process_ns=cpu_ns, elapsed_ns=wall_ns))
            print(8*a.itemsize, op, n, *(f"{k}={v/1000:.3f}" for k, v in times.items()), flush=True)
            args.json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "current", "openblas", "json"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--mkl", type=Path)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--batch-ms", type=float, default=4.)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--quick", action="store_true")
    mode.add_argument("--short", action="store_true", help="short vectors and small matrices")
    mode.add_argument("--large", action="store_true", help="large GEMV and 1024 by 1024 GEMM")
    mode.add_argument("--gemm", nargs="+", type=int, help="square matrix orders for a GEMM-only run")
    mode.add_argument("--depth", nargs="+", type=int, help="normal FP64 (128,k) @ (k,128), one or more k")
    parser.add_argument("--prior", type=Path, help="additional dev10 native bridge")
    parser.add_argument("--older", type=Path, help="additional dev9 native bridge")
    parser.add_argument("--previous-python", type=Path, help="unpacked dev11 wheel for --depth")
    parser.add_argument("--fp64", action="store_true", help="only measure binary64")
    distribution = parser.add_mutually_exclusive_group()
    parser.set_defaults(distribution="uniform")
    distribution.add_argument("--grid", dest="distribution", action="store_const", const="grid",
                              help="round --gemm inputs to multiples of 2^-12")
    distribution.add_argument("--normal", dest="distribution", action="store_const", const="normal",
                              help="use standard normal --gemm inputs")
    distribution.add_argument("--positive", dest="distribution", action="store_const", const="positive",
                              help="use uniform [0, 1) --gemm inputs")
    distribution.add_argument("--scaled", dest="distribution", action="store_const", const="scaled",
                              help="scale the two --gemm inputs by reciprocal powers of two")
    distribution.add_argument("--varying", dest="distribution", action="store_const", const="varying",
                              help="vary --gemm row and column exponents independently from -8 to 8")
    distribution.add_argument("--varying-normal", dest="distribution", action="store_const", const="varying-normal",
                              help="vary standard normal --gemm row and column exponents independently from -8 to 8")
    distribution.add_argument("--outlier", dest="distribution", action="store_const", const="outlier",
                              help="perturb one entry in the last row of the left --gemm input")
    distribution.add_argument("--asymmetric", dest="distribution", action="store_const", const="asymmetric",
                              help="use multiples of 2^-10 and 2^-29 for the two --gemm inputs")
    distribution.add_argument("--split", dest="distribution", action="store_const", const="split",
                              help="signed 15-bit magnitudes on both sides")
    distribution.add_argument("--blocks", dest="distribution", action="store_const", const="blocks",
                              help="22-bit by 23-bit grid for compensated block merges")
    args = parser.parse_args()
    if args.distribution != "uniform" and not args.gemm:
        parser.error("non-default input distributions require --gemm")
    if args.previous_python and not args.depth:
        parser.error("--previous-python requires --depth")
    dims = args.gemm or args.depth
    if dims and (min(dims) < 1 or len(set(dims)) != len(dims)):
        parser.error("dimensions must be positive and distinct")
    if args.depth:
        args.fp64, args.distribution = True, "normal"
    if not 1 <= args.threads <= 32 or args.repeats < 1 or args.batch_ms <= 0:
        parser.error("invalid threads, repeats or batch duration")
    args.json.parent.mkdir(exist_ok=True, parents=True)
    with ExitStack() as stack:
        compare(args, stack)


if __name__ == "__main__":
    main()
