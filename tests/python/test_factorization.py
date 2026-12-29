"""Ownership, shape and numerical contracts for host linear systems."""

from concurrent.futures import ThreadPoolExecutor
import inspect
import math

import numpy as np
import pytest

from radix import core, gpu, linalg as la, tensor


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("n", [0, 1, 5, 31, 32, 33, 67, 101])
def test_factor_and_solve(dtype, n):
    rng = np.random.default_rng(6864 + n)
    a = rng.uniform(-1, 1, (n, n)).astype(dtype)
    a += np.eye(n, dtype=dtype) * max(n, 1)
    a = a[::-1].T
    b = rng.normal(size=(n, 6)).astype(dtype)[:, 1::2]
    f = la.lu_factor(a)
    assert isinstance(f, la.LUFactor)
    assert f.size == n and f.dtype == dtype and not f.singular
    np.testing.assert_equal(np.sort(f.permutation), np.arange(n))
    np.testing.assert_allclose(f.lower @ f.upper, a[f.permutation], atol=2e-13, rtol=2e-14)
    np.testing.assert_equal(np.diag(f.lower), 1)
    np.testing.assert_equal(np.tril(f.upper, -1), 0)
    np.testing.assert_equal(np.triu(f.lower, 1), 0)
    for rhs in (b, b[:, 0], b[:, :0], np.broadcast_to(b[:, :1], (n, 4))):
        x = f.solve(rhs)
        assert x.shape == rhs.shape and x.dtype == dtype and x.flags.writeable
        assert not x.size or x.ctypes.data % core.alignment == 0
        np.testing.assert_equal(x, la.solve(a, rhs))
        np.testing.assert_allclose(a.astype("f8") @ x.astype("f8"), rhs,
                                   atol=4 * np.finfo(dtype).eps, rtol=4 * np.finfo(dtype).eps)
    if n < 35:
        y = f.inv()
        np.testing.assert_equal(la.inv(a), y)
        assert y.dtype == dtype
        np.testing.assert_allclose(a.astype("f8") @ y.astype("f8"), np.eye(n),
                                   atol=2 * np.finfo(dtype).eps)
    expected = np.linalg.slogdet(a.astype("f8"))
    sign, logabs = f.slogdet()
    assert sign == expected[0]
    assert logabs == pytest.approx(expected[1], abs=2e-12)
    assert f.det() == pytest.approx(sign * math.exp(logabs), rel=2e-12)
    assert la.det(a) == f.det() and la.slogdet(a) == f.slogdet()


def test_snapshot_lifetime_and_concurrent_solves():
    a = np.array([[0, 2], [-1, 3]], "f4")
    f = la.LUFactor(a)
    a.fill(0)
    f.permutation[:] = 0
    f.lower[:] = 0
    f.upper[:] = 0
    with ThreadPoolExecutor(max_workers=4) as pool:
        values = list(pool.map(f.solve, [[6, 8], [2, 1]] * 20))
    for i, x in enumerate(values):
        assert x.dtype == "f8"
        np.testing.assert_equal(x, [1, 3] if i % 2 == 0 else [2, 1])
    assert not np.shares_memory(values[0], values[2])
    np.testing.assert_equal(f.inv(), [[1.5, -1], [.5, 0]])
    assert f.solve(np.ones(2, "f2")).dtype == "f4"


@pytest.mark.parametrize("op", [la.solve, la.inv, la.det, la.slogdet, la.cholesky])
def test_dense_signature_and_errors(op):
    a = np.eye(3)
    args = {"a": a, "b": a[:, 0].copy()} if op is la.solve else {"a": a}
    assert tuple(inspect.signature(op).parameters) == tuple(args)
    np.testing.assert_equal(op(*args.values()), op(**args))
    with pytest.raises(TypeError):
        op(*args.values(), out=None)
    with pytest.raises(core.ShapeError):
        op(np.zeros((3, 4)), *tuple(args.values())[1:])
    a[1, 1] = np.inf
    with pytest.raises(ValueError, match="finite"):
        op(*args.values())
    for device in gpu.devices():
        with core.execution(device=device), pytest.raises(TypeError, match="CPU"):
            op(*args.values())


@pytest.mark.parametrize("n, columns", [(8, 17), (33, 5), (63, 22), (96, 65)])
def test_multiple_rhs_residuals(n, columns):
    rng = np.random.default_rng(9100+n)
    a = np.eye(n)*n + rng.uniform(-1, 1, (n, n))
    b = rng.uniform(-1, 1, (n, columns))
    b[:, 0] = 0
    b[:, 1] = a[:, -1]
    b[:, 2] *= 2.**-940
    b[:, 3] *= 2.**900
    x = la.solve(a, b)
    scales = np.max(np.abs(b), axis=0)
    scales[0] = 1
    np.testing.assert_allclose(a @ (x / scales), b / scales, rtol=0., atol=8*np.finfo("f8").eps)
    # The no-SIMD path and the shorter tail use separate residual accumulators.
    with core.execution(simd="scalar"):
        reference = la.solve(a, b)
    np.testing.assert_allclose(x / scales, reference / scales, rtol=0., atol=np.finfo("f8").eps/n)
    np.testing.assert_equal(x[:, 0], 0)


@pytest.mark.parametrize("a", [
    [[0.]], [[1., 1.], [3., 3.]], [[3., 6.], [1., 2.]],
    [[1., 2., 3.], [4., 5., 6.], [7., 8., 9.]],
    [[0., 1., 1.], [0., 1., 2.], [0., 1., 3.]],
])
def test_singular_versus_one_ulp(a):
    f = la.lu_factor(a)
    assert f.singular and f.det() == 0 and f.slogdet() == (0, -math.inf)
    with pytest.raises(la.LinAlgError):
        f.solve(np.ones(len(a)))
    with pytest.raises(la.LinAlgError):
        la.inv(a)
    # This perturbation is smaller than a fixed singularity tolerance.
    eps = np.finfo("f8").eps
    g = la.lu_factor([[1., 1.], [1., 1.+eps]])
    assert not g.singular
    assert g.det() == eps and g.slogdet() == (1, math.log(eps))
    np.testing.assert_equal(g.solve([2., 2.]), [2, 0])
    np.testing.assert_equal(g.inv(), [[1+1/eps, -1/eps], [-1/eps, 1/eps]])


def test_large_disconnected_systems():
    # The weak block straddles two panel boundaries. Separate powers of
    # two overflow and underflow as products but cancel in the determinant.
    n = 65
    a = np.eye(n)
    a[[1, 2], [1, 2]] = 2.**900
    a[[3, 4], [3, 4]] = 2.**-900
    block = np.ix_([0, n-1], [0, n-1])
    a[block] = [[1., 1.], [3., 3.]]
    assert la.lu_factor(a).singular
    assert la.slogdet(a) == (0, -math.inf)
    with pytest.raises(la.LinAlgError):
        la.solve(a, np.ones(n))
    a[-1,-1] = np.nextafter(3., np.inf)
    f = la.lu_factor(a)
    assert not f.singular
    assert f.det() == np.spacing(3.)
    np.testing.assert_array_equal(f.solve(a), np.eye(n))
    assert f.solve(np.empty((n, 0))).shape == (n, 0)
    np.testing.assert_array_equal(f.inv()[block], [[a[-1,-1]/np.spacing(3.), -1/np.spacing(3.)],
                                                  [-3/np.spacing(3.), 1/np.spacing(3.)]])
    a[block] = 2.
    with pytest.raises(la.LinAlgError):
        la.cholesky(a)
    a[-1,-1] = np.nextafter(2., np.inf)
    l = la.cholesky(a)
    np.testing.assert_array_equal(l[block], [[math.sqrt(2), 0.], [math.sqrt(2), math.sqrt(np.spacing(2.))]])


@pytest.mark.parametrize("n", (25, 63, 96))
def test_dense_proportional_rows_and_columns(n):
    rng = np.random.default_rng(946+n)
    a = rng.integers(-4, 5, (n, n)).astype("f8") + np.eye(n)*n
    a[-1] = -3*a[0]
    for v in (a, a.T):
        assert la.lu_factor(v).singular
        assert la.det(v) == 0
        with pytest.raises(la.LinAlgError):
            la.inv(v)
    a = n*np.eye(n) + 1.
    a[-1] = a[0]
    a[:, -1] = a[:, 0]
    with pytest.raises(la.LinAlgError):
        la.cholesky(a)


@pytest.mark.parametrize("order", [1, 3, 6])
def test_finite_inverse_after_overflowing_row_scale(order):
    # H H.T = n I. Each row scale exceeds DBL_MAX, while every exact
    # entry of the inverse is a signed 2**1023.
    h = np.ones((1, 1))
    for _ in range(order):
        h = np.block([[h, h], [h, -h]])
    a = np.ldexp(h, -1023 - order)
    identity = np.eye(len(h))
    expected = np.ldexp(h.T, 1023)
    f = la.lu_factor(a)
    np.testing.assert_array_equal(f.inv(), expected)
    np.testing.assert_array_equal(la.inv(a), expected)
    np.testing.assert_array_equal(f.solve(identity), expected)
    np.testing.assert_array_equal(la.solve(a, identity[:, -1]), expected[:, -1])
    with pytest.raises(la.LinAlgError, match="nonfinite"):
        f.solve(2 * identity[:, 0])
    with pytest.raises(la.LinAlgError, match="nonfinite"):
        la.inv(a * .5)


def test_mixed_rhs_row_scale_preserves_subnormal_bits():
    n = 64
    a = np.eye(n)
    a[0] = 1
    a[0, 0] = 2.**1023
    a[1, :2] = [1, 0]
    b = np.zeros((n, 65))
    b[0, [0, 1, 31, 32, 64]] = [2.**-100, 1, 2.**-70, 2.**-1074, -2.**-50]
    b[2, 5] = 1
    expected = np.zeros_like(b)
    expected[1] = b[0]
    expected[1, 5] = -1
    expected[2, 5] = 1
    f = la.lu_factor(a)
    for threads in (1, 4):
        with core.execution(threads=threads):
            np.testing.assert_array_equal(f.solve(b), expected)
            np.testing.assert_array_equal(f.solve(b[:, 0]), expected[:, 0])


def test_finite_solution_after_forward_substitution_overflow():
    # No row scaling is needed. Only the first column overflows in Ly.
    t = 2.**1023
    a = np.array([[1., 1.], [1., -1.]])
    x = la.solve(a, [[t, t], [-t, t]])
    np.testing.assert_array_equal(x, [[0., t], [t, 0.]])


@pytest.mark.parametrize("left", [-600, -540, -480])
def test_residual_recovers_underflowed_products(left):
    # Each of 64 products rounds to zero, but together they contribute
    # one full subnormal unit. Either operand can be below the safe range.
    a = np.eye(65)
    a[0, 1:] = 2.**left
    b = np.full((65, 19), 2.**(-1080-left))
    b[0] = 0
    expected = b.copy()
    expected[0] = -np.finfo(np.float64).smallest_subnormal
    f = la.lu_factor(a)
    for simd in ("auto", "avx2", "scalar"):
        with core.execution(simd=simd):
            np.testing.assert_array_equal(f.solve(b), expected)
            np.testing.assert_array_equal(f.solve(b[:, 0]), expected[:, 0])


@pytest.mark.parametrize("n", [32, 65, 193])
def test_inverse_recovers_triangular_order(n):
    rng = np.random.default_rng(876 + n)
    upper = np.triu(rng.uniform(-1, 1, size=(n, n))) + n*np.eye(n)
    perm = rng.permutation(n)
    undo = np.argsort(perm)
    for a, zeros in ((upper, np.tril_indices(n, -1)), (upper.T, np.triu_indices(n, 1))):
        for mode in ("auto", "avx2", "scalar"):
            with core.execution(simd=mode, threads=4):
                result = la.inv(a[perm])[:, undo]
            np.testing.assert_array_equal(result[zeros], 0.)
            np.testing.assert_allclose(a @ result, np.eye(n), rtol=0., atol=4*np.finfo(float).eps)
    # Duplicate leading nonzeros prevent a triangular ordering, even
    # though the matrix contains nearly as many zeros as before.
    upper[1, 0] = .125
    x = la.inv(upper[perm])[:, undo]
    assert x[1, 0] != 0
    np.testing.assert_allclose(upper @ x, np.eye(n), rtol=0., atol=4*np.finfo(float).eps)


def test_extreme_scales():
    tiny = np.finfo("f8").smallest_subnormal
    a = np.diag([2.**900, 2.**900, 2.**-900, -2.**-900])
    assert la.det(a) == -1
    assert la.slogdet(a) == (-1, 0)
    np.testing.assert_equal(la.solve(a, a), np.eye(4))
    np.testing.assert_equal(la.solve([[tiny]], [tiny]), [1])
    assert la.det([[tiny]]) == tiny
    for e in (900, -900):
        a = np.diag([-2.**e, 2.**e])
        assert la.slogdet(a) == (-1, pytest.approx(2 * e * math.log(2)))
        assert la.det(a) == (-math.inf if e > 0 else -0.)
        assert np.signbit(la.det(a))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_cholesky(dtype):
    rng = np.random.default_rng(725)
    for n in (0, 1, 10, 38):
        x = rng.normal(size=(n, n)).astype(dtype)
        a = (x.T @ x + np.eye(n, dtype=dtype))[::-1, ::-1]
        l = la.cholesky(a)
        assert l.dtype == dtype and (np.diag(l) > 0).all()
        np.testing.assert_equal(np.triu(l, 1), 0)
        np.testing.assert_allclose(l.astype('f8') @ l.T.astype('f8'), a,
                                   atol=max(1, n) * np.finfo(dtype).eps,
                                   rtol=2 * np.finfo(dtype).eps)
    with pytest.raises(la.LinAlgError, match="symmetric"):
        la.cholesky([[2., 0.], [1., 2.]])
    for a in ([[1, 1], [1, 1]], [[2, 2], [2, 2]], [[1, 2], [2, 1]], [[0]], [[-1]]):
        with pytest.raises(la.LinAlgError, match="positive definite"):
            la.cholesky(a)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_cholesky_vector_and_scalar_agree(dtype):
    rng = np.random.default_rng(7485)
    bits = np.uint32 if dtype == np.float32 else np.uint64
    for n in (13, 32, 47, 65, 132):
        a = rng.uniform(-1, 1, (n, n)).astype(dtype)
        a = (a + a.T) * dtype(.25) + n*np.eye(n, dtype=dtype)
        # A diagonal congruence preserves positive definiteness while
        # forcing some off-diagonal updates below the common guard.
        exponents = np.zeros(n, dtype=np.int32)
        exponents[::7] = -45 if dtype == np.float32 else -380
        for v in (a, np.ldexp(a, exponents[:,None] + exponents[None,:])):
            with core.execution(simd="scalar"):
                reference = la.cholesky(v)
            np.testing.assert_array_equal(la.cholesky(v).view(bits), reference.view(bits))


@pytest.mark.parametrize("simd", ["avx2", "auto"])
def test_cholesky_partial_panel(simd):
    # L has ones down column zero. Put the weak pivot at each of the
    # four possible positions, after several completed columns.
    n = 37
    for i in range(12, 16):
        a = np.ones((n, n)) + np.eye(n)
        a[0, 0] = 1
        a[i, i] = 1 + 2.**-40
        expected = np.eye(n)
        expected[:, 0] = 1
        expected[i, i] = 2.**-20
        with core.execution(simd=simd):
            np.testing.assert_array_equal(la.cholesky(a), expected)
            a[i, i] = 1
            with pytest.raises(la.LinAlgError, match="positive definite"):
                la.cholesky(a)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_cholesky_threaded_stripes(dtype):
    n = 429
    rng = np.random.default_rng(65408)
    a = rng.uniform(-1, 1, (n, n)).astype(dtype)
    a = a + a.T + n * np.eye(n, dtype=dtype)
    bits = np.uint32 if dtype == np.float32 else np.uint64
    with core.execution(threads=1):
        expected = la.cholesky(a).view(bits)
    for simd in ("auto", "avx2"):
        with core.execution(threads=3, simd=simd):
            np.testing.assert_array_equal(la.cholesky(a).view(bits), expected)


def test_diagnostics():
    for op in (la.lu_factor, la.inv, la.det, la.slogdet, la.cholesky):
        for a in ([1, 2], np.zeros((3, 2)), np.zeros((2, 2, 1))):
            with pytest.raises(core.ShapeError):
                op(a)
        for a in ([[math.inf]], [[math.nan]]):
            with pytest.raises(ValueError, match="finite"):
                op(a)
        for a in ([[1j]], tensor.lazy(np.eye(2))):
            with pytest.raises(TypeError):
                op(a)
    for b in (np.ones(1), 1., np.zeros((2, 1, 1)), np.zeros((3, 4))):
        with pytest.raises(core.ShapeError):
            la.solve(np.eye(2), b)
    with pytest.raises(ValueError, match="finite"):
        la.solve([[1.]], [math.nan])
    backing = bytearray(33)
    a = np.ndarray((2, 2), dtype=">f8", buffer=backing, offset=1)
    a[:] = [[2, 1], [0, 1]]
    np.testing.assert_equal(la.solve(a, [8., 2.]), [3, 2])


@pytest.mark.parametrize("n", [63, 64, 65, 96, 131, 257])
def test_lu_panel_pivots(n):
    rng = np.random.default_rng(n + 242)
    a = rng.integers(-7, 8, (n,n)).astype(np.float64)
    a[0, 0] = 0
    a[7, 0], a[-1, 0] = 16, -16  # choose the first maximum
    for matrix in (a, a[:, ::-1], np.ldexp(a, rng.choice([-560, 0, 560], (n, 1)))):
        with core.execution(simd="scalar", threads=1):
            ref = la.lu_factor(matrix)
        for simd in ("avx2", "auto"):
            with core.execution(simd=simd, threads=4):
                f = la.lu_factor(matrix)
                if matrix is a:
                    assert f.permutation[0] == 7
                np.testing.assert_array_equal(f.permutation, ref.permutation)
                np.testing.assert_array_equal(f.lower.view("u8"), ref.lower.view("u8"))
                np.testing.assert_array_equal(f.upper.view("u8"), ref.upper.view("u8"))


@pytest.mark.parametrize("simd", ["auto", "avx2", "scalar"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_lu_parallel_columns(simd, dtype):
    rng = np.random.default_rng(29125)
    n = 97
    a = rng.uniform(-1, 1, (n, n)).astype(dtype) + n * np.eye(n, dtype=dtype)
    rhs = rng.uniform(-1, 1, (n, 385)).astype(dtype)
    # Split in the middle of a row. Exercise both tile widths and
    # the final single column of a strided right-hand side.
    if dtype is np.float64:
        scales = rng.choice([-520, 0, 520], size=(n, 1))
        a, rhs = np.ldexp(a, scales), np.ldexp(rhs, scales)
    inputs = (rhs[:, :65], rhs[:, ::-1])
    with core.execution(simd=simd, threads=1):
        factor = la.lu_factor(a)
        solutions = [factor.solve(x) for x in inputs]
        inv = factor.inv()
    with core.execution(simd=simd, threads=4):
        for x, ref in zip(inputs, solutions):
            np.testing.assert_array_equal(factor.solve(x).view("u1"), ref.view("u1"))
        np.testing.assert_array_equal(factor.inv().view("u1"), inv.view("u1"))
