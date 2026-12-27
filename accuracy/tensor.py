"""Check tensor sums, parallel dot products and matrix products against MPFR."""

import argparse
import csv
from pathlib import Path

import gmpy2 as g
import numpy as np

from radix import core, gpu, linalg, tensor
from radix import complex as cx


def rounded(value, bits):
    with g.context(g.ieee(bits)):
        return float(+value)


def row_sum(row, bits):
    return rounded(g.fsum([g.mpfr(float(x)) for x in row]), bits)


def exact_dot(x, y, bits, conjugate=False):
    real, imag = [], []
    for a, b in zip(x, y):
        u, v, w, z = (g.mpfr(float(t)) for t in (a.real, a.imag, b.real, b.imag))
        if conjugate:
            v = -v
        real.extend((u*w, -v*z))
        imag.extend((u*z, v*w))
    return complex(rounded(g.fsum(real), bits), rounded(g.fsum(imag), bits))


def check(name, backend, bits, result, reference):
    a, b = np.asarray(result), np.asarray(reference)
    if a.shape != b.shape:
        raise AssertionError((name, a.shape, b.shape))

    def errors(x, y):
        return np.count_nonzero((x != y) | (np.signbit(x) != np.signbit(y)))

    count = errors(a.real, b.real)
    if np.iscomplexobj(b):
        count += errors(a.imag, b.imag)
    if count and backend != "NumPy":
        raise ArithmeticError((name, backend, bits, count))
    return name, backend, bits, b.size, count


def label(d):
    return f"gpu:{d.index} {d.backend} {d.name}"


def graph_rows(name, devices, bits, op, args, expected, *, vectors=False):
    """Evaluate the same MPFR cases through compiled programs, reusing vector plans."""
    for d in (None, *devices):
        data = args if d is None else tuple(gpu.asarray(a, device=d) for a in args)
        samples = (data,)
        if vectors:
            samples = (tuple(a[i] for a in data) for i in range(data[0].shape[0]))
        plan = None
        results = []
        for inputs in samples:
            if plan is None:
                root = op(*map(tensor.lazy, inputs))
                plan = tensor.plan(root, device="cpu" if d is None else d)
            value = plan(*inputs)
            if isinstance(value, gpu.Array):
                value = value.numpy()
            results.append(value)
        yield check("graph_" + name, "CPU" if d is None else label(d), bits,
                    results if vectors else results[0], expected)


def rows(dtype, devices, *, graphs=False):
    bits = np.finfo(dtype).bits
    rng = np.random.default_rng(1605)
    limit = 55 if bits == 32 else 480

    def random(shape):
        return np.ldexp(rng.uniform(-1, 1, shape), rng.integers(-limit, limit, shape)).astype(dtype)

    # Separate equal and opposite terms by a small, nonzero remainder.
    a = random((513, 128))
    r = rng.normal(size=(len(a), 1)).astype(dtype)
    x = np.concatenate([a, r, -a[:, ::-1]], axis=1)
    x[::2] = random(x[::2].shape)
    small = np.finfo(dtype).smallest_subnormal
    x[1::16, 128] = small
    x[3::16, 128] = -small
    expected = np.array([row_sum(row, bits) for row in x], dtype)
    for axis, data in ((1, x), (0, x.T.copy())):
        name = f"sum_axis{axis}"
        for threads in (1, 8):
            with core.execution(threads=threads):
                yield check(name, f"CPU-{threads}", bits, tensor.sum(data, axis), expected)
        for d in devices:
            yield check(name, label(d), bits, gpu.asarray(data, device=d.index).sum(axis), expected)
        yield check(name, "NumPy", bits, np.sum(data, axis=axis), expected)
        if graphs:
            yield from graph_rows(name, devices, bits, lambda z: z.sum(axis), (data,), expected)

    mat = random((129, 385))
    vector = random(385)
    expected = np.array([rounded(g.fsum([g.mpfr(float(a))*float(b) for a, b in zip(row, vector)]), bits)
                         for row in mat], dtype)
    yield check("matvec", "CPU", bits, linalg.matvec(mat, vector), expected)
    for d in devices:
        result = linalg.matvec(gpu.asarray(mat, device=d), gpu.asarray(vector, device=d))
        yield check("matvec", label(d), bits, result.numpy(), expected)
    yield check("matvec", "NumPy", bits, mat @ vector, expected)
    if graphs:
        yield from graph_rows("matvec", devices, bits, linalg.matvec, (mat, vector), expected)

    # A rectangular, multi-column product exercises row/column indexing,
    # cancellation, exceptional exponent ranges and scalar replay.
    lhs, rhs = x[:17], random((x.shape[1],11))
    rhs[:,0] = 1
    expected = np.array([[rounded(g.fsum([g.mpfr(float(a))*float(b) for a,b in zip(row,col)]), bits)
                          for col in rhs.T] for row in lhs],dtype)
    yield check("matmul","CPU",bits,linalg.matmul(lhs,rhs),expected)
    for d in devices:
        result = gpu.asarray(lhs,device=d) @ gpu.asarray(rhs,device=d)
        yield check("matmul",label(d),bits,result.numpy(),expected)
    yield check("matmul","NumPy",bits,lhs@rhs,expected)
    if graphs:
        yield from graph_rows("matmul", devices, bits, tensor.matmul, (lhs, rhs), expected)

    shape = (64, 257)
    u = random(shape) + 1j*random(shape)
    v = random(shape) + 1j*random(shape)
    for name in ("dot", "vdot"):
        expected = [exact_dot(x, y, bits, name == "vdot") for x, y in zip(u, v)]
        for backend, library in (("CPU", cx), ("NumPy", np)):
            op = getattr(library, name)
            yield check("complex_" + name, backend, bits, [op(x, y) for x, y in zip(u, v)], expected)
        for d in devices:
            op = getattr(cx,name)
            result = [op(gpu.asarray(x,device=d),gpu.asarray(y,device=d)) for x,y in zip(u,v)]
            yield check("complex_"+name,label(d),bits,result,expected)
        if graphs:
            yield from graph_rows("complex_"+name, devices, bits, getattr(cx, name), (u, v), expected, vectors=True)
    expected = [[exact_dot(x,y,bits) for y in v[:9]] for x in u[:13]]
    for d in devices:
        result = gpu.asarray(u[:13],device=d) @ gpu.asarray(v[:9].T,device=d)
        yield check("complex_matmul",label(d),bits,result.numpy(),expected)
    if graphs:
        yield from graph_rows("complex_matmul", devices, bits, cx.matmul, (u[:13], v[:9].T), expected)

    # Non-power-of-two lengths span several blocks. Reverse the canceling
    # halves so the group reduction cannot rely on local cancellation.
    n = 65539
    x, y = random((6,n)), random((6,n))
    for i in (1, 3, 5):
        x[i, n//2+1:] = -x[i, :n//2][::-1]
        y[i, n//2+1:] = y[i, :n//2][::-1]
        x[i, n//2] = [small, -small, 1][i//2]
        y[i, n//2] = 1
    expected = [rounded(g.fsum([g.mpfr(float(a))*float(b) for a,b in zip(row,col)]),bits)
                for row,col in zip(x,y)]
    for backend, op in (("CPU",linalg.dot), ("NumPy",np.dot)):
        yield check("long_dot",backend,bits,[op(a,b) for a,b in zip(x,y)],expected)
    for d in devices:
        actual = [linalg.dot(gpu.asarray(a,device=d),gpu.asarray(b,device=d)) for a,b in zip(x,y)]
        yield check("long_dot",label(d),bits,actual,expected)
    if graphs:
        yield from graph_rows("long_dot", devices, bits, linalg.dot, (x, y), expected, vectors=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True, type=Path)
    parser.add_argument("--graphs", action="store_true", help="also check reusable native execution plans")
    args = parser.parse_args()
    devices = gpu.devices()
    # Enough bits to contain the whole binary64 product range plus carries.
    with g.context(precision=4352), args.csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["operation", "backend", "component_bits", "results", "mismatched_components"])
        for dtype in (np.float32, np.float64):
            for row in rows(dtype, [d for d in devices if dtype is np.float32 or d.fp64], graphs=args.graphs):
                print(row, flush=True)
                writer.writerow(row)


if __name__ == "__main__":
    main()
