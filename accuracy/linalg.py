"""Compare all real linear algebra outputs with high-precision MPFR reductions."""

import argparse
import json
import math
from pathlib import Path

import gmpy2 as g
import numpy as np

import radix
from radix import linalg
from .check import ulps


def verify(samples, seed, backend=False):
    rng = np.random.default_rng(seed)
    results = []
    # Products of finite doubles are integer multiples of 2^-2148 and
    # smaller than 2^2048. Even 65,537 such terms fit exactly at 4608 bits.
    for dtype, bits in [(np.float32, 32), (np.float64, 64)]:
        rows = {op: dict(bits=bits, op=op, count=0, max_ulp=0, inexact=0)
                for op in ("sum", "mean", "dot", "norm", "matvec", "vecmat", "matmul")}
        target = g.ieee(bits)

        def check(op, actual, reference):
            with g.context(target):
                # Reductions start from +0. Preserve the negative sign when
                # a nonzero negative result rounds to zero.
                expected = 0.0 if reference == 0 else float(+reference)
            actual = float(actual)
            if not (math.isfinite(expected) and math.isfinite(actual)):
                distance = 0 if actual == expected else math.inf
            else:
                distance = ulps(actual, expected, bits)
            wrong_zero = actual == expected == 0 and math.copysign(1, actual) != math.copysign(1, expected)
            if distance or wrong_zero:
                raise ArithmeticError(f"{bits} {op} #{rows[op]['count']}: {actual} vs {expected}")
            row = rows[op]
            row["count"] += 1
            row["max_ulp"] = max(row["max_ulp"], distance)
            row["inexact"] += int(distance != 0)

        def data(n, wide):
            a = rng.uniform(-1, 1, n).astype(dtype)
            if wide:
                info = np.finfo(dtype)
                exponents = rng.integers(info.minexp - info.nmant, info.maxexp, size=n)
                with np.errstate(under="ignore"):
                    a = np.ldexp(a, exponents)
            return a

        def vector(x):
            return [g.mpfr(float(t)) for t in x]

        def dot(a, b):
            return g.fsum([x * y for x, y in zip(a, b, strict=True)])

        def reductions(x, y):
            a, b = vector(x), vector(y)
            total, squares = g.fsum(a), dot(a, a)
            check("sum", linalg.sum(x), total)
            average = total / len(x)
            check("mean", linalg.mean(x), average)
            check("mean", radix.tensor.mean(x), average)
            check("dot", linalg.dot(x, y), dot(a, b))
            check("dot", linalg.dot(x, x), squares)
            check("norm", linalg.norm(x), g.sqrt(squares))

        with g.context(precision=4608):
            for i in range(samples):
                n = (1, 2, 3, 7, 16, 31, 65, 127)[i % 8]
                x = data(n, i % 3 != 0)
                y = data(n, i % 3 == 1)
                if i % 4 == 2:
                    x[-1] = -x[0]
                    y[-1] = y[0]
                reductions(x, y)

            # Construct exact root midpoints then nudge by one squared
            # subnormal, far below the precision of a rounded square sum.
            info = np.finfo(dtype)
            for odd in (0, 1):
                for nudged in (0, 1):
                    for n in (7, 64, 128, 4097) if backend else (7,):
                        x = np.zeros(n, dtype=dtype)
                        x[0] = 1 + odd * info.eps
                        if bits == 64:
                            x[1] = 2.0 ** -26
                        else:
                            x[1:3] = 2.0 ** -12
                        x[3:6] = [odd * info.eps, info.eps / 2, nudged * info.smallest_subnormal]
                        for shift in (-info.minexp // 2, 0, info.minexp // 2):
                            with np.errstate(under="ignore"):
                                y = np.ldexp(x, shift)
                            a = vector(y)
                            check("norm", linalg.norm(y), g.sqrt(dot(a, a)))

            shapes = [(3, n, w) for n, w in [(1, 1), (3, 31), (7, 32), (17, 33), (65, 5)]]
            if backend:
                for n in (*range(2, 18), 31, 32, 33, 63, 64, 65, 127, 128, 129,
                          255, 256, 257, 511, 512, 513, 1023, 1024, 1025, 2047,
                          2048, 2049, 4095, 4096, 4097, 8191, 8192, 8193, 65537, 65539):
                    reductions(data(n, False), data(n, False))
                # A shift sampled from the first packet must not hide larger
                # terms, negative prefixes or a transition into a new block.
                if bits == 32:
                    for n in (259, 513, 8192, 8207):
                        for start in (0., 2.0 ** -80, 1.):
                            x, y = -abs(data(n, False)), abs(data(n, False))
                            x[:4] = start
                            x[16:32] *= dtype(2.0 ** 60)
                            x[32:48] = -x[16:32]
                            y[32:48] = y[16:32]
                            reductions(x, y)
                if bits == 64:
                    for n in (128, 129, 4095, 4096, 4097, 16383):
                        x, y = rng.standard_normal((2, n))
                        for scale in (-443, -33, 0, 30, 443):
                            a = np.ldexp(x, scale)
                            reductions(a, np.ldexp(y, scale))
                # Exercise exact grid checks and perturb a tie by a term far
                # below any guard digit. Vary both signs and block boundaries.
                for n in (32, 64, 128, 1024, 4096, 8192):
                    for sign in (-1., 0., 1.):
                        x = np.zeros(n, dtype=dtype)
                        x[0], x[n // 2], x[-1] = 1, info.eps / 2, sign * info.smallest_subnormal
                        reductions(x, np.ones_like(x))
                # A tie across workers, nudged by one smallest subnormal.
                x = np.zeros(65537, dtype=dtype)
                x[[0, 32768, -1]] = [1, np.finfo(dtype).eps / 2, np.finfo(dtype).smallest_subnormal]
                reductions(x, np.ones_like(x))
                shapes += [(4, 4, 4), (7, 15, 13), (8, 16, 16), (9, 17, 7), (15, 127, 15),
                           (16, 128, 16), (17, 129, 17), (17, 257, 19), (33, 257, 65), (5, 1025, 9),
                           (12, 32, 3), (19, 1024, 4), (4, 4097, 5)]

            for height, n, width in shapes:
                for wide in (False, True) if height == 3 else (False,):
                    a = data(height * n, wide).reshape(height, n)
                    b = data(n * width, wide).reshape(n, width)
                    if height == 5:
                        # Vary the scale of each output by powers of two. Tiny
                        # cells must survive even when the global bound is large.
                        limit = 80 if bits == 32 else 400
                        a = np.ldexp(a, np.linspace(-limit, limit, height, dtype=int)[:, None])
                        b = np.ldexp(b, np.linspace(-limit, limit, width, dtype=int))
                    y = linalg.matvec(a, b[:, 0])
                    c = linalg.matmul(a, b)
                    columns = list(map(vector, b.T))
                    z = linalg.vecmat(a[0], b)
                    for i, row in enumerate(map(vector, a)):
                        check("matvec", y[i], dot(row, columns[0]))
                        for j, col in enumerate(columns):
                            exact = dot(row, col)
                            check("matmul", c[i, j], exact)
                            if not i:
                                check("vecmat", z[j], exact)
            if backend:
                # Horizontal folds on AVX2 and AVX-512, masked final loads,
                # one row outside the speculative range and half-way cases
                # separated only by the smallest input subnormal.
                for k in (8, 9, 10, 11, 12, 13, 14, 15, 16, 31, 63, 256, 513, 4095, 8192, 8193, 16384, 16385):
                    a = data(19*(k+3), False).reshape(19, k+3)[:, 1:k+1]
                    x = data(k, False)
                    x[:5] = [1., 1., 1., 0.5, -0.5]
                    a[1, -1] = info.max
                    a[4] *= 4
                    a[5:9] = 0
                    a[5, :3] = [1., info.eps/2, info.smallest_subnormal]
                    a[6, :3] = [1., info.eps/2, -info.smallest_subnormal]
                    a[7, 4] = info.smallest_subnormal
                    a[8, :3] = [info.max, -info.max, info.smallest_subnormal]
                    a[17, -1] = -3*k
                    v = vector(x)
                    for mat in (a, a[::-1].copy()):
                        y = linalg.matvec(mat, x)
                        for row, value in zip(mat, y, strict=True):
                            check("matvec", value, dot(vector(row), v))
                for k, n in ((127, 255), (128, 256), (129, 257), (512, 1025), (513, 4097),
                             (2048, 513), (4096, 63),
                             (16384, 17), (16385, 9)):
                    x = data(k, False)
                    a = data(k*n, False).reshape(k,n)
                    # Exercise the last partial vector, oversized coefficients,
                    # a midpoint nudged by the smallest subnormal and signed zeros.
                    a[:, -1] = 0
                    x[:3] = [1., info.eps/2, info.smallest_subnormal]
                    a[:3, -1] = 1
                    a[-1, 0] = info.max
                    a[:, 2] = info.smallest_subnormal
                    a[:, 3] = -info.smallest_subnormal
                    z = linalg.vecmat(x, a)
                    yt = linalg.matvec(a.T, x)
                    columns = np.stack([x, x[::-1], -x]).T
                    rhs = linalg.matmul(a.T, columns)
                    lhs = linalg.matmul(columns.T, a)
                    v = vector(x)
                    for j in (0, 2, 3, n//2, n-8, n-1):
                        exact = dot(v, vector(a[:,j]))
                        check("vecmat", z[j], exact)
                        check("matvec", yt[j], exact)
                        check("matmul", rhs[j, 0], exact)
                        check("matmul", lhs[2, j], -exact)
            if backend and bits == 64:
                # Exercise the shared row/column products, the final task
                # splits and rejection of a single off-grid value. Sample
                # boundary cells to keep the MPFR work linear in depth.
                for k, kind in [(128, "signed"), (513, "positive"), (1025, "signed"),
                                (1025, "reject"), (8192, "signed"), (513, "scaled"),
                                (1024, "asymmetric"), (2049, "mixed"), (4097, "normal"),
                                (129, "fixed"), (512, "fixed"), (1025, "fixed"), (1024, "normal"),
                                (257, "split-left"), (513, "split-right"), (513, "blocks"),
                                (1025, "blocks"), (2049, "normal"), (8193, "normal"),
                                (16384, "normal"), (16385, "normal")]:
                    height = 104 if kind == "normal" else 99
                    a = rng.uniform(0 if kind == "positive" else -1, 1, (height, k))
                    b = rng.uniform(0 if kind == "positive" else -1, 1, (k, 113))
                    if kind == "reject":
                        b[-2, -1] = 2.**-60
                    elif kind == "normal":
                        a = rng.standard_normal(a.shape)
                        b = rng.standard_normal(b.shape)
                    elif kind in ("scaled", "mixed"):
                        if kind == "mixed":
                            a[31, -2] = 2.**-60
                            b[-1, 16] = -2.**-62
                        a = np.ldexp(a, rng.integers(-449, 451, (99, 1)))
                        b = np.ldexp(b, rng.integers(-449, 451, (1, 113)))
                    elif kind in ("split-left", "split-right", "blocks"):
                        p, q = {"split-left": (30, 12), "split-right": (10, 29),
                                "blocks": (24, 25)}[kind]
                        for x, width in ((a, p), (b, q)):
                            x[:] = np.trunc(x * 2.**width) * 2.**-width
                        a[0] = 2.**-p - 1
                        b[:, 0] = 1 - 2.**-q
                    elif kind == "fixed":
                        # Maximal signed coefficients force short integer
                        # blocks and repeated merges across an odd tail.
                        x = rng.integers(-32767, 32768, a.shape)
                        y = rng.integers(-4095, 4096, b.shape)
                        x[0] = 32767
                        y[:, 0], y[:, -1] = 4095, -4095
                        a = np.ldexp(x.astype(float), rng.integers(-449, 451, (99, 1)) - 15)
                        b = np.ldexp(y.astype(float), rng.integers(-449, 451, (1, 113)) - 12)
                    elif kind == "asymmetric":
                        a = np.ldexp(np.rint(a * 2.**10), 190)
                        b = np.ldexp(np.rint(b * 2.**29), -229)
                    c = linalg.matmul(a, b)
                    cols = [0, 15, 16, 63, 64, 112]
                    columns = [vector(b[:, j]) for j in cols]
                    for i in (0, 31, 32, height - 1):
                        row = vector(a[i])
                        for j, col in zip(cols, columns, strict=True):
                            check("matmul", c[i, j], dot(row, col))
        results.extend(rows.values())
    return dict(version=radix.__version__, mpfr=g.mpfr_version(), precision=4608,
                seed=seed, samples=samples, backend=radix.core.backend, fma=radix.core.fma_enabled,
                threads=radix.core.thread_limit(), gemm=linalg.gemm_backend(), extended=backend, results=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=256)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--backend", action="store_true", help="include SIMD, panel and thread boundaries")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    report = verify(args.samples, args.seed, args.backend)
    for row in report["results"]:
        print(row["bits"], row["op"], row["count"], "max ULP", row["max_ulp"])
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
