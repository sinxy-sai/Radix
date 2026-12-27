"""Alternate end-to-end CPU calls against NumPy. Inputs are allocated before timing."""

import argparse
import csv
import os
import platform
import statistics
import sys
import timeit
from functools import partial
from pathlib import Path

import numpy as np

import radix
from radix import arithmetic as ar, complex as cx, core, elementary as el, linalg as la, tensor


def vectors(n, dtype, rng):
    x = rng.uniform(.01, .99, n).astype(dtype)
    y = rng.uniform(.01, .99, n).astype(dtype)
    mask = x > y
    k = rng.integers(-15, 16, n, dtype="i4")
    for name in ("add", "subtract", "multiply", "divide", "minimum", "maximum", "fmin", "fmax",
                 "copysign", "nextafter", "less", "remainder", "divmod"):
        yield name, getattr(ar, name), getattr(np, name), (x, y)
    yield "negate", ar.negate, np.negative, (x,)
    for name in ("abs", "rint", "floor", "trunc", "ceil"):
        yield name, getattr(ar, name), getattr(np, name), (x,)
    yield "multiply_add", ar.multiply_add, lambda a, b, c: a * b + c, (x, y, y)
    yield "clip", ar.clip, np.clip, (x, y, x)
    yield "isfinite", ar.isfinite, np.isfinite, (x,)
    yield "logical_and", ar.logical_and, np.logical_and, (mask, y > x)
    yield "where", ar.where, np.where, (mask, x, y)
    for name in ("sqrt", "exp", "exp2", "expm1", "log", "log2", "log10", "log1p",
                 "sin", "cos", "tan", "tanh", "sinh", "cosh", "cbrt", "frexp", "modf"):
        yield name, getattr(el, name), getattr(np, name), (x,)
    yield "pow", el.pow, np.power, (x, y)
    yield "atan2", el.atan2, np.arctan2, (x, y)
    # No dedicated NumPy ufunc. Stay away from integer and half-integer axes.
    yield "sinpi", el.sinpi, lambda a: np.sin(a*np.pi), (x,)
    yield "cospi", el.cospi, lambda a: np.cos(a*np.pi), (x,)
    for name in ("asin", "acos", "atan", "asinh", "acosh", "atanh"):
        yield name, getattr(el, name), getattr(np, "arc" + name[1:]), (x+1 if name == "acosh" else x,)
    yield "ldexp", el.ldexp, np.ldexp, (x, k)
    yield "hypot", el.hypot, np.hypot, (x, y)
    yield "sincos", el.sincos, lambda a: (np.sin(a), np.cos(a)), (x,)
    yield "sum", la.sum, np.sum, (x,)
    if hasattr(la, "mean"):
        yield "mean", la.mean, np.mean, (x,)
    yield "norm", la.norm, np.linalg.norm, (x,)
    yield "dot", la.dot, np.dot, (x, y)


def matrices(n, dtype, rng):
    a = rng.uniform(-.5, .5, (n, n)).astype(dtype)
    a = a + a.T + np.eye(n, dtype=dtype)*n
    b = rng.uniform(-1, 1, n).astype(dtype)
    left = rng.standard_normal((n, n)).astype(dtype)
    right = rng.standard_normal((n, n)).astype(dtype)
    yield "matvec", la.matvec, np.matmul, (a, b)
    if hasattr(la, "vecmat"):
        yield "vecmat", la.vecmat, np.matmul, (b, a)
    yield "matmul", la.matmul, np.matmul, (left, right)
    yield "gram", la.matmul, np.matmul, (left, left.T)
    yield "symmetric_square", la.matmul, np.matmul, (a, a)
    if hasattr(la, "solve"):
        yield "solve", la.solve, np.linalg.solve, (a, b)
        for name in ("det", "inv", "cholesky"):
            if name == "det" and n > (24 if dtype == np.float32 else 128):
                continue  # avoid overflowing the NumPy reference
            yield name, getattr(la, name), getattr(np.linalg, name), (a,)


def graphs(n, dtype, rng):
    """Execute a prebound CPU plan and the matching NumPy expression."""
    x, y, z = rng.uniform(.01, .99, (3, n)).astype(dtype)
    a, b, c = map(tensor.lazy, (x, y, z))

    def chain(x, y, z):
        return (x - y) * (x + y) + z

    def pair(x, y, z):
        diff, total = x - y, x + y
        return diff * total + z, diff * z + total

    def repeated(x, y, z):
        for _ in range(8):
            x = (x + y) * z - y
        return x

    def bind(expr, ref, *args):
        # Planning and shape checks at bind time are outside the loop.
        # Each invocation sees the same inputs and returns fresh arrays.
        return tensor.plan(expr, device="cpu"), partial(ref, *args) if args else ref, ()

    yield "add", *bind(a + b, np.add, x, y)
    yield "multiply_add", *bind(a * b + c, lambda x, y, z: x * y + z, x, y, z)
    yield "chain", *bind(chain(a, b, c), chain, x, y, z)
    yield "pair", *bind(pair(a, b, c), pair, x, y, z)
    yield "repeated", *bind(repeated(a, b, c), repeated, x, y, z)
    yield "reverse", *bind(chain(tensor.lazy(x[::-1]), tensor.lazy(y[::-1]), c),
                           chain, x[::-1], y[::-1], z)
    yield "where", *bind(ar.where(a > b, a + c, b - c),
                         lambda: np.where(x > y, x + z, y - z))
    yield "sincos", *bind((el.sin(a) + el.cos(a)) * c, lambda: (np.sin(x) + np.cos(x)) * z)

    # Separate destinations keep the correctness check independent. Provide
    # NumPy with reusable intermediate storage as well as its final result.
    out, ref, scratch = (np.empty_like(x) for _ in range(3))

    def bind_out(expr, reference, dst=out):
        plan = tensor.plan(expr, device="cpu", out=dst)
        if plan() is not dst:
            raise ValueError("plan did not return its destination")
        return plan, reference, ()

    def multiply_add_into():
        np.multiply(x, y, out=ref)
        return np.add(ref, z, out=ref)

    def chain_into():
        np.subtract(x, y, out=ref)
        np.add(x, y, out=scratch)
        np.multiply(ref, scratch, out=ref)
        return np.add(ref, z, out=ref)

    yield "add_out", *bind_out(a + b, partial(np.add, x, y, out=ref))
    yield "multiply_add_out", *bind_out(a * b + c, multiply_add_into)
    yield "chain_out", *bind_out(chain(a, b, c), chain_into)
    yield "reverse_out", *bind_out(a + b, partial(np.add, x, y, out=ref[::-1]), out[::-1])


def matrix_layouts(n, dtype, rng):
    """Compare logical matrix layouts, including a small result with a long inner dimension."""
    a, b = rng.standard_normal((2, n, n)).astype(dtype)
    x = rng.standard_normal(n).astype(dtype)
    yield "matvec@transposed", la.matvec, np.matmul, (a.T, x)
    yield "vecmat@transposed", la.vecmat, np.matmul, (x, a.T)
    for layout, lhs, rhs in (("left", a.T, b), ("right", a, b.T), ("both", a.T, b.T),
                             ("stride", a[::-1, ::2], b[::2, ::-1])):
        yield f"matmul@{layout}", la.matmul, np.matmul, (lhs, rhs)
    yield "gram@rows", la.matmul, np.matmul, (a, a.T)
    yield "gram@columns", la.matmul, np.matmul, (a.T, a)
    # n=1024 reaches k=8193 and exceeds 4 MiB in both precisions.
    depth = 8*n + 1
    short = rng.standard_normal((5, depth)).astype(dtype)
    long = rng.standard_normal((min(129, n), depth)).astype(dtype)
    yield "matmul@wide", la.matmul, np.matmul, (short, long.T)
    yield "matmul@tall", la.matmul, np.matmul, (long.T.copy().T, short.T.copy())


def structured(n, dtype, rng):
    """Time products with at most one nonzero term per output."""
    a = rng.standard_normal((n, n)).astype(dtype)
    d = rng.standard_normal(n).astype(dtype)
    column = d[:, None]
    row = np.ascontiguousarray(a[0:1])
    diag = np.diag(d)
    selected = diag[rng.permutation(n)]
    for name, factors in (("outer", (column, row)), ("diagonal_left", (diag, a)),
                          ("diagonal_right", (a, diag)), ("select_rows", (selected, a)),
                          ("select_columns", (a, selected))):
        yield name, la.matmul, np.matmul, factors


def collectives(n, dtype, rng):
    """Reduce a contiguous matrix by rows, by columns and as one vector."""
    a = rng.uniform(.98, 1.02, (n, n)).astype(dtype)
    for name in ("sum", "mean", "norm", "min", "max", "prod"):
        fn = getattr(tensor, name)
        ref = np.linalg.norm if name == "norm" else getattr(np, name)
        for label, axis in (("rows", 1), ("columns", 0), ("all", None)):
            def call(f, axis=axis):
                return lambda x: f(x, axis=axis)

            yield f"{name}@{label}", call(fn), call(ref), (a,)


def orthogonal(n, dtype, rng):
    a = rng.standard_normal((2*n,n)).astype(dtype)
    b = rng.standard_normal(2*n).astype(dtype)
    yield "qr", la.qr, np.linalg.qr, (a,)
    if hasattr(la, "eigh"):
        symmetric = a[:n] + a[:n].T
        yield "eigh", la.eigh, np.linalg.eigh, (symmetric,)
        yield "eigvalsh", la.eigvalsh, np.linalg.eigvalsh, (symmetric,)
    yield "svd", la.svd, lambda x: np.linalg.svd(x, full_matrices=False), (a,)
    yield "svdvals", la.svdvals, lambda x: np.linalg.svd(x, compute_uv=False), (a,)
    yield "matrix_rank", la.matrix_rank, np.linalg.matrix_rank, (a,)
    yield "pinv", la.pinv, np.linalg.pinv, (a,)
    yield "lstsq", la.lstsq, np.linalg.lstsq, (a,b)


def complex_vectors(n, dtype, rng):
    a, b = (rng.uniform(-.75, .75, (2, n, 2)).astype(dtype)
            .view(np.complex64 if dtype == np.float32 else np.complex128).reshape(2, n))
    for name in ("add", "subtract", "multiply", "divide", "dot", "vdot"):
        yield name, getattr(cx, name), getattr(np, name), (a, b)
    for name in ("add", "subtract", "multiply", "divide"):
        yield f"{name}_scalar", getattr(cx, name), getattr(np, name), (a, a.dtype.type(-1.125+.3125j))
    yield "divide_real", cx.divide, np.divide, (a, a.dtype.type(.75))
    for name in ("conj", "abs", "angle", "sqrt", "exp", "exp2", "expm1", "log", "log1p", "sin", "cos"):
        yield name, getattr(cx, name), getattr(np, name), (a,)


def complex_matrices(n, dtype, rng):
    a, b = (rng.standard_normal((2, n, n, 2)).astype(dtype)
            .view(np.complex64 if dtype == np.float32 else np.complex128).reshape(2, n, n))
    yield "matmul", cx.matmul, np.matmul, (a, b)
    yield "gram", cx.matmul, np.matmul, (a, a.conj().T)


def layouts(n, dtype, rng):
    """Preallocated outputs at controlled byte offsets within separate pages."""
    item = np.dtype(dtype).itemsize
    quantum = (256 * 1024) // item
    step = ((n+quantum-1)//quantum)*quantum
    storage = np.empty(2*step+n+4096//item, dtype=dtype)
    x, y = storage[:n], storage[step:step+n]
    x[:] = rng.uniform(.01, .99, n)
    y[:] = rng.uniform(.01, .99, n)
    for name in ("add", "multiply", "divide", "minimum"):
        for offset in (0, 48, 112, 256, 512, 4096-64):
            begin = 2*step + offset//item
            z = storage[begin:begin+n]

            def bind(fn):
                return lambda x, y, out: fn(x, y, out=out)

            yield f"{name}@{offset}B", bind(getattr(ar, name)), bind(getattr(np, name)), (x, y, z)


def strides(n, dtype, rng):
    """Benchmark unit, reversed, non-unit and zero strides with supplied outputs."""
    x, y = rng.uniform(.01, .99, (2, 2*n)).astype(dtype)
    z = np.empty_like(x)
    for layout, a, b, out in (("dense", x[:n], y[:n], z[:n]),
                              ("reverse", x[:n][::-1], y[:n], z[:n]),
                              ("step2", x[::2], y[1::2], z[::2]),
                              ("broadcast", x[:n], np.broadcast_to(y[:1], (n,)), z[:n])):
        for name in ("add", "multiply", "divide", "pow", "exp", "sin", "log", "sqrt"):
            unary = name in ("exp", "sin", "log", "sqrt")
            if unary and layout == "broadcast":
                continue
            rad = getattr(el if unary or name == "pow" else ar, name)
            ref = getattr(np, "power" if name == "pow" else name)

            def bind(fn, unary=unary):
                if unary:
                    return lambda x, out: fn(x, out=out)
                return lambda x, y, out: fn(x, y, out=out)

            yield f"{name}@{layout}", bind(rad), bind(ref), (a, out) if unary else (a, b, out)


def in_place(n, dtype, rng):
    x = rng.uniform(.05, .95, n).astype(dtype)
    y = rng.uniform(.05, .95, n).astype(dtype)
    for name in ("sqrt", "exp", "expm1", "log", "sin", "cos", "tan", "asin", "atan", "tanh",
                 "cbrt", "hypot", "pow", "atan2"):
        def bind(fn, binary=name in ("hypot", "pow", "atan2")):
            if binary:
                return lambda a: fn(a, y, out=a)
            return lambda a: fn(a, out=a)
        other = dict(pow="power", asin="arcsin", atan="arctan", atan2="arctan2").get(name, name)
        yield name, bind(getattr(el, name)), bind(getattr(np, other)), (x,)


def validate(x, ref, dtype, n, name):
    if name == "eigh":
        d, q = x
        expected, v = ref
        tol = np.finfo(dtype).eps * 64*np.sqrt(n)
        np.testing.assert_allclose(d, expected, atol=tol, rtol=tol)
        np.testing.assert_allclose(q.T @ q, np.eye(n), atol=tol, rtol=tol)
        np.testing.assert_allclose((q*d) @ q.T, (v*expected) @ v.T, atol=tol, rtol=tol)
        return
    if name in ("qr", "svd"):
        # Basis vectors have arbitrary signs. Check reconstruction and
        # orthogonality independently of a backend's choice of basis.
        q, r = (x[0], x[1]) if name == "qr" else (x[0], x[1][:,None]*x[2])
        expected = ref[0] @ ref[1] if name == "qr" else (ref[0]*ref[1]) @ ref[2]
        tol = np.finfo(dtype).eps * 64*np.sqrt(n)
        np.testing.assert_allclose(q @ r, expected, atol=tol, rtol=tol)
        np.testing.assert_allclose(q.T @ q, np.eye(n), atol=tol, rtol=tol)
        if name=="svd":
            np.testing.assert_allclose(x[1],ref[1],atol=tol,rtol=tol)
            np.testing.assert_allclose(x[2] @ x[2].T,np.eye(n),atol=tol,rtol=tol)
        return
    if isinstance(ref, tuple):
        for a, b in zip(x, ref, strict=True):
            validate(a, b, dtype, n, name)
        return
    if np.asarray(ref).dtype.kind in "biu":
        np.testing.assert_array_equal(x, ref)
    else:
        eps = np.finfo(dtype).eps
        tol = eps * max(8, 2 * np.sqrt(n))
        if name in ("pinv","lstsq","svdvals","eigvalsh"):
            tol = eps * 64*np.sqrt(n)
        # NumPy forms det through exp(slogdet), so its relative error
        # scales with the magnitude of the logarithm. Independent rational
        # checks in accuracy/test_systems.py do not use this timing guard.
        if name == "det":
            tol = max(tol, 4 * eps * abs(np.log(abs(ref))))
        products = ("matmul", "gram", "symmetric_square", "matvec", "vecmat", "cholesky")
        atol = tol * n if name.partition("@")[0] in products else tol
        np.testing.assert_allclose(x, ref, atol=atol, rtol=tol)


def measure(radix_fn, numpy_fn, args, target, rounds):
    # Use the same timing loop. Calibrate independent iteration counts so
    # even an expensive reference does not limit the faster implementation.
    timers = [timeit.Timer("fn(*args)", globals=dict(fn=fn, args=args)) for fn in (radix_fn, numpy_fn)]
    counts = []
    for timer in timers:
        n = 1
        while (elapsed := timer.timeit(n)) < target/8 and n < 1 << 18:
            n *= 4
        counts.append(max(1, round(target*n/max(elapsed, 1e-9))))
    samples = [[], []]
    for r in range(rounds):
        for i in ((1, 0) if r % 2 else (0, 1)):
            samples[i].append(1e9 * timers[i].timeit(counts[i]) / counts[i])
    rad, numpy = map(statistics.median, samples)
    ratios = [y/x for x, y in zip(*samples, strict=True)]
    return round(rad, 2), round(numpy, 2), round(statistics.median(ratios), 4)


def measure_in_place(radix_fn, numpy_fn, args, target, rounds):
    # Each call consumes an untouched row. Restore all input rows between
    # batches, outside the timed loop, so repeated exp/log do not drift
    # into overflow, subnormal, or invalid domains.
    x, = args
    count = min(4096, max(1, (8 << 20) // x.nbytes))
    data = np.empty((count, x.size), x.dtype)
    rows = list(data)
    samples = [[], []]
    for r in range(rounds):
        for i in ((1, 0) if r % 2 else (0, 1)):
            fn = (radix_fn, numpy_fn)[i]
            timer = timeit.Timer("for row in rows: fn(row)", globals=dict(fn=fn, rows=rows))
            total = calls = 0
            while total < target:
                data[:] = x
                total += timer.timeit(1)
                calls += count
            samples[i].append(1e9 * total / calls)
    rad, numpy = map(statistics.median, samples)
    ratios = [y/x for x, y in zip(*samples, strict=True)]
    return round(rad, 2), round(numpy, 2), round(statistics.median(ratios), 4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--sizes", type=int, nargs="+", default=[32, 4096, 65536])
    parser.add_argument("--matrices", type=int, nargs="+", default=[4, 32, 128])
    parser.add_argument("--rounds", type=int, default=9)
    parser.add_argument("--ms", type=float, default=5.)
    parser.add_argument("--bits", type=int, nargs="+", choices=(32, 64), default=[32, 64])
    parser.add_argument("--seed", type=int, default=445)
    parser.add_argument("--cases", nargs="+", help="only time the given operations")
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--graphs", action="store_true", help="time already bound CPU expression plans")
    scope.add_argument("--layouts", action="store_true", help="time only controlled offsets with out=")
    scope.add_argument("--inplace", action="store_true", help="reuse each operation's first input as its output")
    scope.add_argument("--strides", action="store_true", help="time contiguous and strided arrays with out=")
    scope.add_argument("--complex", action="store_true", help="time complex operations by component precision")
    scope.add_argument("--orthogonal", action="store_true", help="time real decompositions on (2n, n) inputs and (n, n) symmetric matrices")
    scope.add_argument("--matrix-layouts", action="store_true", help="time transposed, sliced and narrow real matrix products")
    scope.add_argument("--structured", action="store_true", help="time outer, diagonal and permutation products")
    scope.add_argument("--collectives", action="store_true", help="time axis reductions on square matrices")
    options = parser.parse_args()
    if options.rounds < 1 or options.ms <= 0 or min(options.sizes+options.matrices) < 1:
        parser.error("positive sizes, timing interval and round count required")
    args = (options.ms/1000, options.rounds)
    configs = (("layout", layouts, options.sizes),) if options.layouts else (
        ("vector", vectors, options.sizes), ("matrix", matrices, options.matrices))
    if options.graphs:
        configs = (("graph", graphs, options.sizes),)
    if options.inplace:
        configs = (("inplace", in_place, options.sizes),)
    if options.strides:
        configs = (("strides", strides, options.sizes),)
    if options.complex:
        configs = (("complex_vector", complex_vectors, options.sizes),
                   ("complex_matrix", complex_matrices, options.matrices))
    if options.orthogonal:
        configs = (("orthogonal", orthogonal, options.matrices),)
    if options.matrix_layouts:
        configs = (("matrix_layout", matrix_layouts, options.matrices),)
    if options.structured:
        configs = (("structured", structured, options.matrices),)
    if options.collectives:
        configs = (("collectives", collectives, options.matrices),)
    options.csv.parent.mkdir(parents=True, exist_ok=True)
    with options.csv.open("w", encoding="utf-8", newline="") as report:
        writer = csv.writer(report)
        writer.writerow(("version", "numpy", "python", "backend", "threads", "openblas_threads",
                         "scope", "bits", "n", "op", "rounds", "radix_ns", "numpy_ns", "numpy_over_radix"))
        header = (radix.__version__, np.__version__, platform.python_version(), core.backend,
                  core.thread_limit(), os.environ.get("OPENBLAS_NUM_THREADS", "default"))
        for bits in options.bits:
            dtype = np.float32 if bits == 32 else np.float64
            for scope, cases, sizes in configs:
                for n in sizes:
                    rows = []
                    for name, rad, ref, data in cases(n, dtype, np.random.default_rng([options.seed, bits, n])):
                        if options.cases and name.partition("@")[0] not in options.cases:
                            continue
                        if scope == "inplace":
                            a = data[0].copy()
                            actual = rad(a)
                            if actual is not a:
                                raise ValueError(f"{name} did not return out")
                        else:
                            actual = rad(*data)
                        if scope in ("layout", "strides"):
                            if actual is not data[-1]:
                                raise ValueError(f"{name} did not return out")
                            actual = actual.copy()  # both calls reuse the same destination
                        size = n*n if scope == "collectives" and name.endswith("@all") else n
                        if scope == "matrix_layout":
                            size = data[0].shape[-1]
                        expected = ref(data[0].copy()) if scope == "inplace" else ref(*data)
                        if scope == "structured":
                            np.testing.assert_array_equal(actual, expected)
                        else:
                            validate(actual, expected, dtype, size, name)
                        del actual
                        timing = measure_in_place if scope == "inplace" else measure
                        stats = timing(rad, ref, data, *args)
                        writer.writerow((*header, scope, bits, n, name, options.rounds, *stats))
                        rows.append(stats[-1])
                    if rows:
                        report.flush()
                        print(scope, bits, n, f"{sum(v>1 for v in rows)}/{len(rows)}",
                              f"geometric mean {statistics.geometric_mean(rows):.3f}x", flush=True)


if __name__ == "__main__":
    main()
