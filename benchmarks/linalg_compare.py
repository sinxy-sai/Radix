"""Compare two installed Radix builds, Python APIs and direct CBLAS on the same inputs."""

import argparse
import ctypes as ct
import json
import os
from pathlib import Path
import platform
import random
from statistics import median
from time import perf_counter_ns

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


def bridge(path):
    module = library(path)
    fn = module.time_linalg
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
    args = (8 * a.itemsize, OPS.index(op), n, a.ctypes.data, b.ctypes.data, out.ctypes.data)

    def measure(count):
        result = driver(*args, count, symbol, abi)
        if result < 0:
            raise RuntimeError("native timing failed")
        return result if count else out.copy()
    return measure


def inputs(np, op, n, dtype, seed):
    rng = np.random.default_rng(seed + n + OPS.index(op))
    matrix = op in ("matvec", "matmul")
    a = rng.uniform(-1, 1, (n, n) if matrix else n).astype(dtype)
    b = rng.uniform(-1, 1, (n, n) if op == "matmul" else n).astype(dtype)
    shape = (n, n) if op == "matmul" else (n,) if matrix else ()
    return a, b, np.empty(shape, dtype)


def compare(args):
    # These must precede the first NumPy/Radix import in a fresh process.
    for variable in ("RADIX_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[variable] = str(args.threads)
    os.environ.update(MKL_DYNAMIC="FALSE", MKL_INTERFACE_LAYER="LP64",
                      OMP_WAIT_POLICY="PASSIVE", KMP_BLOCKTIME="0")
    import numpy as np
    import radix

    if radix.linalg.thread_limit() != args.threads:
        raise ValueError("Radix thread setting was not applied")
    previous, current = bridge(args.baseline), bridge(args.current)
    targets, info = configure_blas(args)
    numpy_ops = dict(sum=np.sum, dot=np.dot, norm=np.linalg.norm, matvec=np.matmul, matmul=np.matmul)
    report = dict(radix=radix.__version__, numpy=np.__version__, backend=radix.core.backend,
                  baseline="dev3", candidate="dev4", gemm=radix.linalg.gemm_backend(),
                  fma=radix.core.fma_enabled, platform=platform.platform(), threads=args.threads,
                  seed=args.seed, repeats=args.repeats, batch_ms=args.batch_ms, blas=info, results=[])
    order = random.Random(args.seed)
    sizes = [(op, n) for op in OPS[:3] for n in (4096, 1048576)]
    sizes += [("matvec", n) for n in (64, 1024)]
    sizes += [("matmul", n) for n in (64, 256, 512)]
    if args.large:
        sizes = [("matvec", 2048), ("matvec", 4096), ("matmul", 1024)]
    if args.short:
        sizes = [(op, n) for op in OPS[:3] for n in (4, 8, 16, 32, 64)]
        sizes += [(op, n) for op in OPS[3:] for n in (4, 8, 16, 32)]
    if args.quick:
        sizes = [(op, 4096 if op in OPS[:3] else 64) for op in OPS]
    for dtype, prefix in [(np.float32, "s"), (np.float64, "d")]:
        for op, n in sizes:
            a, b, out = inputs(np, op, n, dtype, args.seed)
            data = (a,) if op in ("sum", "norm") else (a, b)
            runners = dict(dev3=native_time(previous, op, n, a, b, out),
                           dev4=native_time(current, op, n, a, b, out),
                           python=python_time(getattr(radix.linalg, op), data),
                           numpy=python_time(numpy_ops[op], data))
            if op in BLAS:
                for name, (lib, pattern, abi) in targets.items():
                    symbol = getattr(lib, pattern.format(prefix + BLAS[op]))
                    runners[name] = native_time(current, op, n, a, b, out, symbol, abi)

            # Untimed full-output check. BLAS and NumPy use different precision policies.
            values = {name: np.asarray(fn(0), dtype=dtype) for name, fn in runners.items()}
            reference = values["dev3"]
            deviations = {}
            for name, v in values.items():
                if v.shape != out.shape or not np.all(np.isfinite(v)):
                    raise ArithmeticError((name, op, n, v.shape))
                diff = float(np.max(np.abs(v.astype(float) - reference.astype(float))))
                deviations[name] = diff
                if name in ("dev4", "python"):
                    np.testing.assert_array_max_ulp(v, reference, maxulp=int(op == "norm"))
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
            for _ in range(args.repeats):
                order.shuffle(names)
                for name in names:
                    samples[name].append(runners[name](counts[name]))
            times = {name: median(seq) for name, seq in samples.items()}
            report["results"].append(dict(op=op, n=n, bits=8*a.itemsize, max_abs_diff=deviations,
                                          iterations=counts, samples_ns=samples, median_ns=times))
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
    args = parser.parse_args()
    if not 1 <= args.threads <= 32 or args.repeats < 1 or args.batch_ms <= 0:
        parser.error("invalid threads, repeats or batch duration")
    args.json.parent.mkdir(exist_ok=True, parents=True)
    compare(args)


if __name__ == "__main__":
    main()
