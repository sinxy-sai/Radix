import gc
import math
from fractions import Fraction

import numpy as np
import pytest

from radix import core, linalg as la, tensor


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("n", [3, 4, 7, *range(8, 41), 47, 48, 63, 64, 65, 127, 511, 1024, 2047, 2048, 2049, 4095, 4096, 4097])
def test_reduction_rounding_intervals(dtype, n):
    info = np.finfo(dtype)
    x = np.full(n, -0., dtype=dtype)
    y = np.ones_like(x)
    assert not np.signbit(la.sum(x)) and not np.signbit(tensor.mean(x))
    for sign in (-1., 1.):
        for half, even in ((.5, 1.), (1.5, 1. + 2 * float(info.eps))):
            # A sum and an average exactly between two adjacent numbers.
            # Include both choices of the even neighbor. A single nonzero
            # subnormal at the end must reverse either tie when appropriate.
            x[[0, 1, -1]] = (sign, sign * half * info.eps, 0.)
            assert la.sum(x) == la.dot(x, y) == sign * even
            x[[0, 1]] *= n
            assert tensor.mean(x) == sign * even
            x[-1] = sign * (1. if half == .5 else -1.) * info.smallest_subnormal
            assert tensor.mean(x) == sign * (1. + float(info.eps))
        x.fill(-0.)
        x[-1] = sign * info.smallest_subnormal
        result = tensor.mean(x)
        assert result == 0. and np.signbit(result) == (sign < 0)


@pytest.mark.parametrize("n", [127, 128, 511, 512, 513, 1024, 4128])
def test_checked_double_reductions(n):
    rng = np.random.default_rng(3062)
    x = rng.uniform(-1., 1., n)
    y = rng.normal(size=n)
    a = rng.uniform(-1., 1., (9, n))
    # A large value in one of the last vector lanes, ordinary rows
    # and a much smaller row exercise different guards and the tails.
    x[31] = 16.
    a[6, n // 8 * 8 - 1] = np.nextafter(16., np.inf)
    a[7] *= 2.**-120
    def reference(v):
        return float(sum(Fraction(p) * Fraction(q) for p, q in zip(v, y)))
    assert la.dot(x, y) == reference(x)
    assert la.sum(x) == math.fsum(x)
    assert la.sum(a[6]) == math.fsum(a[6])
    assert la.dot(a[6], y) == reference(a[6])
    np.testing.assert_array_equal(la.matvec(a, y), [reference(v) for v in a])
    for v in (x, a[6], a[7], x * 2.**600, x * 2.**-600):
        expected = math.hypot(*v)
        assert abs(la.norm(v) - expected) <= math.ulp(expected)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("n", [32, 64, 2048, 4096, 8192, 65536])
@pytest.mark.parametrize("simd", ["auto", "avx2"])
def test_exact_sum_replay(dtype, n, simd):
    info = np.finfo(dtype)
    x = np.zeros(n, dtype=dtype)
    x[0], x[n // 2] = 1, info.eps / 2
    above = float(np.nextafter(dtype(1), dtype(2)))
    with core.execution(simd=simd):
        for delta, expected in ((0, 1.), (info.smallest_subnormal, above), (-info.smallest_subnormal, 1.)):
            x[-3] = delta
            assert la.sum(x) == expected
            assert tensor.mean(x) == expected / n
        # The last full packet must participate in the grid check.
        x[n // 2] = -1
        assert la.sum(x) == -info.smallest_subnormal
        assert np.signbit(tensor.mean(x))
        x[-3] = 0
        assert la.sum(x) == 0 and not np.signbit(la.sum(x))
        x[-1] = -np.inf
        assert la.sum(x) == -np.inf


@pytest.mark.parametrize("n", [128, 129, 4095, 4096, 4097, 16383])
def test_shifted_reduction_scales(n):
    # Include a tiny leading product, zero sample, large exponent gap and
    # a prefix that leaves the bias interval before cancelling exactly.
    rng = np.random.default_rng(191 * n)
    x = rng.uniform(.01, .99, n)
    y = rng.uniform(.01, .99, n)
    ref = float(sum(Fraction(u) * Fraction(v) for u, v in zip(x, y)))
    for exponent in (-450, -33, 0, 30, 442):
        a, b = np.ldexp(x, exponent), np.ldexp(y, exponent)
        assert la.dot(a, b) == math.ldexp(ref, 2 * exponent)
        assert la.sum(a) == math.fsum(a)
        assert la.dot(a, a) == la.dot(a, a.copy())
        with core.execution(simd="scalar"):
            exact_norm = la.norm(a)
        assert la.norm(a) == exact_norm
    for i in (9, 31, n // 32 * 32 - 38):
        a = np.zeros(n)
        a[i], a[i+32], a[-2], a[-3] = 2.**800, -2.**800, 1., 2.**-53
        a[8] = np.finfo(float).smallest_subnormal
        assert la.sum(a) == la.dot(a, np.ones(n)) == np.nextafter(1., np.inf)
        a[i] = np.inf
        assert la.sum(a) == la.norm(a) == np.inf
        assert np.isnan(la.dot(a, np.zeros(n)))


@pytest.mark.parametrize("simd", ["auto", "avx2"])
def test_matrix_partial_sum_check(simd):
    rng = np.random.default_rng(1767)
    with core.execution(simd=simd):
        for k in (64, 67, 512, 1025):
            for exponent in (-200, 0, 200):
                a = np.ldexp(rng.uniform(-1., 1., (17, k)), exponent)
                x = np.ones(k)
                # One temporary excursion in a later lane, one in a tail
                # and a scale change in the middle of the matrix.
                a[2, 13], a[2, 45] = 2.**500, -2.**500
                a[11, -1] = -2.**500
                a[12:] *= 2.**-80
                ref = np.array([math.fsum(row) for row in a])
                np.testing.assert_array_equal(la.matvec(a, x), ref)
                np.testing.assert_array_equal(la.vecmat(x, a.T.copy()), ref)
                a[6, 19] = np.nan
                a[13, -2] = -np.inf
                ref[6], ref[13] = np.nan, -np.inf
                np.testing.assert_array_equal(la.matvec(a, x), ref)
                np.testing.assert_array_equal(la.vecmat(x, a.T.copy()), ref)


@pytest.mark.parametrize("k,n", [(8, 320), (17, 336), (129, 512), (521, 1280)])
def test_vecmat_wide_panels(k, n):
    # Include row padding, a partial group of eight rows and the two
    # halves of the final 16-column packet.
    f = np.finfo(np.float32)
    rng = np.random.default_rng(k + n)
    x = rng.standard_normal(k, dtype=np.float32)
    a = rng.standard_normal((k, n+3), dtype=np.float32)[:, :n]
    x[[0, 1, -2, -1]] = [1, 1, -.5, 1]
    a[:, -16:] = 0
    a[0, -16:-14] = 1
    a[1, -16:-14] = f.eps/2
    a[-1, -16:-14] = [f.smallest_subnormal, -f.smallest_subnormal]
    a[-2, -8] = f.smallest_subnormal
    a[0, -7], a[1, -7], a[-1, -7] = f.max, -f.max, f.smallest_subnormal
    a[-1, -2:] = [-np.inf, np.nan]
    with core.execution(simd="scalar", threads=1):
        expected = la.vecmat(x, a)
    assert expected[-16] == 1 + f.eps and expected[-15] == 1
    assert expected[-7] == f.smallest_subnormal
    for threads in (1, 4):
        with core.execution(threads=threads):
            actual = la.vecmat(x, a)
        np.testing.assert_array_equal(actual, expected)
        assert actual[-8] == 0 and np.signbit(actual[-8])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_matvec_batches(dtype):
    rng = np.random.default_rng(932)
    f = np.finfo(dtype)
    for k in (8, 9, 11, 13, 14, 15, 31, 32, 66, 257, 1009, 8192):
        a = rng.normal(size=(35, k+2)).astype(dtype)[:, 1:-1]
        x = rng.normal(size=k).astype(dtype)
        x[:6] = [1., 1., 1., -.5, 0., .5]
        a[1, -1] = 8*k
        a[3, 0], a[4, 4], a[10, -1] = np.nan, np.inf, -np.inf
        a[5:9] = 0
        a[5, :3] = [1., f.eps/2, f.smallest_subnormal]
        a[6, :3] = [1., f.eps/2, -f.smallest_subnormal]
        a[7, 3] = f.smallest_subnormal
        a[8, :3] = [f.max, -f.max, f.smallest_subnormal]
        a[16:20] *= dtype(2**56)
        with core.execution(simd="scalar", threads=1):
            expected = la.matvec(a, x)
        assert expected[5] == 1 + f.eps and expected[6] == 1
        assert expected[7] == 0 and np.signbit(expected[7])
        assert expected[8] == f.smallest_subnormal
        for mode in ("avx2", "auto"):
            with core.execution(simd=mode, threads=4):
                for m in (a, a[::-1].copy()[::-1]):
                    dst = np.full(2 * len(m), dtype(17), dtype=dtype)
                    y = dst[::2]
                    assert la.matvec(m, x, out=y) is y
                    for result in (y, la.matvec(m, x), la.matmul(m, x[:, None])[:, 0]):
                        np.testing.assert_equal(result, expected)
                        np.testing.assert_equal(np.signbit(result[expected == 0]), np.signbit(expected[expected == 0]))
                    np.testing.assert_equal(dst[1::2], 17)


def test_vectors():
    assert set(la.__all__) == {
        "sum", "mean", "dot", "norm", "matvec", "vecmat", "matmul", "gemm_backend",
        "LinAlgError", "LUFactor", "lu_factor", "solve", "inv", "det", "slogdet", "cholesky",
        "qr", "eigh", "eigvalsh", "svd", "svdvals", "matrix_rank", "pinv", "lstsq",
    }
    assert la.gemm_backend() in ("avx512", "avx2_fma", "scalar")
    if not core.fma_enabled:
        assert la.gemm_backend() == "scalar"
    assert not hasattr(la, "thread_limit")
    assert la.sum([]) == la.dot([], []) == la.norm([]) == 0.0
    assert la.sum([1e16, 1, -1e16]) == 1.0
    assert la.dot(a=[1, 2, 3], b=(4, 5, 6)) == 32.0
    assert la.sum(np.array([1, 2], dtype=">f8")) == 3
    assert la.norm(np.array([3, 4], dtype=np.float16)) == 5
    assert la.sum([math.inf, 1]) == math.inf
    assert math.isnan(la.sum([math.inf, -math.inf]))
    assert math.isnan(la.dot([math.inf], [0]))
    assert math.isnan(la.norm([math.nan]))
    assert la.norm([math.nan, math.inf]) == math.inf


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_rounding_and_overflow(dtype):
    info = np.finfo(dtype)
    m, tiny, eps = info.max, info.smallest_subnormal, info.eps
    vector = lambda v: np.array(v, dtype=dtype)
    assert la.sum(vector([m, m, -m, -m, tiny])) == tiny
    assert la.sum(vector([1, eps / 2, tiny])) == 1 + float(eps)
    assert la.sum(vector([1, eps / 2])) == 1
    assert la.sum(vector([m, m])) == math.inf
    assert la.sum(vector([m, m, -math.inf])) == -math.inf
    assert la.dot(vector([-tiny]), vector([0.5])) == 0
    assert math.copysign(1, la.dot(vector([-tiny]), vector([0.5]))) == -1
    assert la.dot(vector([tiny, tiny]), vector([0.5, 0.5])) == tiny
    assert la.dot(vector([m, m, 1]), vector([2, -2, 1])) == 1
    assert la.dot(vector([m, m, 1]), vector([2, -2, math.inf])) == math.inf
    a = vector([[m, m, 1], [1, 0, 0]])
    b = vector([[2, 0], [-2, 0], [1, -1]])
    np.testing.assert_array_equal(la.matmul(a, b), [[1, -1], [2, 0]])
    np.testing.assert_array_equal(la.matvec(a, b[:, 0]), [1, 2])


@pytest.mark.parametrize("scale", [1.0, 1e-300, 1e300, math.ulp(0.0)])
def test_scaled_norm(scale):
    values = [3 * scale, -4 * scale]
    assert abs(la.norm(values) - math.hypot(*values)) <= math.ulp(math.hypot(*values))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("m,k,n", [(2, 3, 5), (8, 11, 33), (2, 8, 65), (0, 3, 5), (3, 0, 5), (2, 3, 0)])
def test_strided_products(dtype, m, k, n):
    rng = np.random.default_rng(21)
    a = rng.normal(size=(k, m)).astype(dtype).T
    b = rng.normal(size=(k, n)).astype(dtype)[:, ::-1]
    x = rng.normal(size=k).astype(dtype)[::-1]
    a.setflags(write=False)
    y, c = la.matvec(a, x), la.matmul(a, b)
    assert c.shape == (m, n) and y.shape == (m,)
    for result in [y, c]:
        assert result.dtype == dtype and result.flags.c_contiguous
        if result.size:
            assert result.ctypes.data % core.alignment == 0
    tol = 8 * np.finfo(dtype).eps
    np.testing.assert_allclose(c, a.astype(float) @ b.astype(float), rtol=tol, atol=tol)
    np.testing.assert_allclose(y, a.astype(float) @ x.astype(float), rtol=tol, atol=tol)
    for i in range(m):
        assert y[i] == la.dot(a[i], x)
        for j in range(n):
            assert c[i, j] == la.dot(a[i], b[:, j])


def test_dtype_alignment_lifetime():
    a = np.array([[1, 2], [3, 4]], np.float32)
    x = np.ndarray((2,), dtype=np.float64, buffer=bytearray(17), offset=1)
    x[:] = [5, 6]
    y = la.matvec(a, x)
    col = la.matmul(a, [[1, 3], [2, 4]])[:, 1]
    del a, x
    gc.collect()
    assert y.dtype == col.dtype == np.float64
    np.testing.assert_array_equal(y, [17, 39])
    np.testing.assert_array_equal(col, [11, 25])


@pytest.mark.parametrize("fn,args", [
    (la.sum, (1,)), (la.norm, ([[1]],)), (la.dot, ([1], [1, 2])),
    (la.dot, ([[1]], [1])), (la.matvec, ([1], [1])), (la.matvec, ([[1]], [[1]])),
    (la.matvec, ([[1, 2]], [1])), (la.matmul, ([[1]], [1])),
    (la.matmul, (np.zeros((1, 1, 1)), [[1]])), (la.matmul, ([[1, 2]], [[1, 2]])),
])
def test_no_broadcast(fn, args):
    with pytest.raises(core.ShapeError):
        fn(*args)


def test_real_only():
    with pytest.raises(TypeError):
        la.dot([1j], [1])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_parallel_reduction_boundaries(dtype):
    info = np.finfo(dtype)
    x = np.zeros(65537, dtype=dtype)
    y = np.ones_like(x)
    x[[0, 32768, -1]] = [1, info.eps / 2, info.smallest_subnormal]
    expected = 1 + float(info.eps)
    assert la.sum(x) == la.dot(x, y) == expected
    x[-1] = -info.smallest_subnormal
    assert la.sum(x) == la.dot(x, y) == 1
    x.fill(0)
    x[[1, 32770]] = [info.max / 2, info.smallest_subnormal]
    assert la.norm(x) == info.max / 2
    x[-1] = np.nan
    assert math.isnan(la.norm(x))
    x[2] = np.inf
    assert math.isinf(la.norm(x))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_packed_rounding_and_specials(dtype):
    info = np.finfo(dtype)
    a = np.zeros((17, 257), dtype=dtype)
    b = np.ones((257, 19), dtype=dtype)
    a[:, [0, 127, 128, -1]] = [info.max, 1, info.eps / 2, -info.max]
    # The first and last rows of B span different depth panels.
    b[0, 0] = b[-1, 0] = 2
    b[128, 16] = np.nextafter(dtype(1), dtype(2))
    b[-1, 17] = np.inf
    b[-2, 18] = np.nan
    c = la.matmul(a, b)
    assert np.all(c[:, :16] == 1)
    assert np.all(c[:, 16] == 1 + float(info.eps))
    assert np.all(np.isneginf(c[:, 17]))
    assert np.all(np.isnan(c[:, 18]))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("m,k,n", [(4, 4, 4), (7, 16, 13), (9, 17, 18), (33, 257, 65)])
def test_panel_midpoint_and_reuse(dtype, m, k, n):
    info = np.finfo(dtype)
    a = np.zeros((m, k), dtype=dtype)
    b = np.ones((k, n), dtype=dtype)
    # Exact tie and both sides of it in the final depth panel.
    a[:, [0, 1, -1]] = [1, info.eps / 2, info.smallest_subnormal]
    b[-1, 0::3], b[-1, 1::3] = 0, -1
    held = la.matmul(a, b)
    expected = np.ones_like(held)
    expected[:, 2::3] += info.eps
    np.testing.assert_array_equal(held, expected)
    a.fill(0)
    np.testing.assert_array_equal(la.matmul(a, b), 0)
    a[:, -1] = -info.smallest_subnormal
    b[-1, :] = 0.5
    z = la.matmul(a, b)
    assert np.all(z == 0) and np.signbit(z).all()
    b[0, -1] = np.inf
    assert np.isnan(la.matmul(a, b)[:, -1]).all()
    np.testing.assert_array_equal(held, expected)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("k", [8192, 8193])
def test_maximum_packed_depth(dtype, k):
    a = np.ones((4, k), dtype=dtype)
    b = np.ones((k, 5), dtype=dtype)
    a[0, 1::2] = -1
    b[-1, 0] = 2
    expected = np.full((4, 5), k, dtype=dtype)
    expected[0] = k % 2
    expected[:, 0] += a[:, -1]
    np.testing.assert_array_equal(la.matmul(a, b), expected)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("k", [31, 32, 63, 64, 65, 129, 4097, 8192, 8193])
def test_gemv_rounding_and_independent_rows(dtype, k):
    info = np.finfo(dtype)
    a = np.zeros((19, k), dtype=dtype)
    x = np.ones(k, dtype=dtype)
    # Results on either side of a tie, with the perturbation in a tail.
    a[:, 0] = 1
    a[:, 1] = info.eps / 2
    a[0::3, -1] = info.smallest_subnormal
    a[1::3, -1] = -info.smallest_subnormal
    a[4, 2] = np.nan
    a[10, -1] = np.inf
    a[12, [0, 1, 2, -1]] = [info.max, 1, -info.max, 0]
    a[16, [0, 1, -1]] = [1, -1, -info.smallest_subnormal]
    x[-1] = 0.5
    actual = la.matvec(a, x)
    expected = np.array([la.dot(row, x) for row in a], dtype=dtype)
    np.testing.assert_array_equal(actual, expected)
    assert actual[0] == 1 + float(info.eps)
    assert actual[1] == actual[2] == actual[12] == 1
    assert actual[16] == 0 and np.signbit(actual[16])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("n", [63, 64, 65, 4095, 4096, 4097, 65537])
def test_norm_scale_and_tail(dtype, n):
    x = np.zeros(n, dtype=dtype)
    scales = (1., 2.**-400, 2.**397, 2.**450, 2.**-451) if dtype == np.float64 else (1., 2.**-125, 2.**124)
    for scale in scales:
        x[0], x[-1] = 3 * scale, -4 * scale
        assert la.norm(x) == 5 * scale
    x[n // 2] = np.nan
    assert math.isnan(la.norm(x))
    x[n // 2 + 1] = np.inf
    assert math.isinf(la.norm(x))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_parallel_pack_barrier(dtype):
    # Cross both the packing and compute thresholds, including the last
    # partial panels. Reuse the workspace through every exit path.
    a = np.ones((133, 257), dtype=dtype)
    b = np.ones((257, 129), dtype=dtype)
    expected = la.matmul(a, b)
    np.testing.assert_array_equal(expected, 257)
    a.fill(0)
    np.testing.assert_array_equal(la.matmul(a, b), 0)
    a.fill(1)
    b[-1, -1] = np.nan
    changed = la.matmul(a, b)
    np.testing.assert_array_equal(changed[:, :-1], 257)
    assert np.isnan(changed[:, -1]).all()
    b[-1, -1] = -1
    np.testing.assert_array_equal(la.matmul(a, b)[:, -1], 255)
    np.testing.assert_array_equal(expected, 257)


@pytest.mark.parametrize("n", [63, 64, 127, 129, 4095, 4096, 4097, 65537])
def test_single_precision_self_dot(n):
    x = np.zeros(n, dtype=np.float32)
    tiny = np.finfo(np.float32).smallest_subnormal
    x[0], x[32] = 1., 2.**-12
    assert la.dot(x, x) == 1.
    x[-1] = tiny  # The exact total is just above the midpoint.
    assert la.dot(x, x) == float(np.nextafter(np.float32(1), np.float32(2)))
    x[0], x[32] = 2.**-75, 0
    assert la.dot(x, x) == float(tiny)
    x[-1] = 0
    assert la.dot(x, x) == 0 and not np.signbit(la.dot(x, x))
    x[-1] = np.finfo(np.float32).max
    assert la.dot(x, x) == np.inf
    x[0] = np.nan
    assert math.isnan(la.dot(x, x))


def test_parallel_calls_with_live_outputs():
    from concurrent.futures import ThreadPoolExecutor

    rng = np.random.default_rng(803)
    a = rng.normal(size=(129, 257))
    b = rng.normal(size=(257, 129))
    expected = la.matmul(a, b)
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: la.matmul(a, b), range(12)))
    for value in results:
        np.testing.assert_array_equal(value, expected)
        assert not np.shares_memory(value, expected)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_linalg_input_dispatch(dtype):
    # Contiguous inputs may be immutable, byte-swapped or unaligned.
    a = np.arange(1, 13, dtype=dtype).reshape(3, 4)
    x = np.arange(1, 5, dtype=dtype)
    u = np.ndarray(x.shape, dtype=dtype, buffer=bytearray(x.nbytes + 1), offset=1)
    u[:] = x
    a.setflags(write=False)
    x.setflags(write=False)
    for y in (x, u, x.astype(x.dtype.newbyteorder("S")), x.astype(np.float16), x.tolist()):
        assert la.dot(a=x, b=y) == 30
        assert isinstance(la.sum(y), float) and la.sum(y) == 10
        precision = np.float32 if np.asarray(y).dtype.itemsize <= 4 else np.float64
        assert la.norm(y) == float(precision(math.sqrt(30)))
        np.testing.assert_array_equal(la.matvec(a=a, x=y), [30, 70, 110])
        b = np.asarray(y).reshape(-1, 1)
        v = la.matmul(a=a, b=b)
        np.testing.assert_array_equal(v[:, 0], [30, 70, 110])
        assert v.dtype == (dtype if np.asarray(y).dtype.itemsize <= 4 else np.float64)
    assert la.matmul(a, x.astype(np.int16)[:, None]).dtype == np.float64
    with pytest.raises(TypeError):
        la.dot(x, np.zeros_like(x, dtype=np.complex128))


@pytest.mark.parametrize("k", [32, 127, 1023, 1024, 1025, 2049])
def test_gemm_exact_grid_and_rejection(k):
    rng = np.random.default_rng(762)
    x = rng.integers(-8192, 8192, size=(9, k))
    y = rng.integers(-8192, 8192, size=(k, 17))
    a = np.ldexp(x.astype(float), -381)
    b = np.ldexp(y.astype(float), 352)
    expected = np.ldexp((x @ y).astype(float), -29)
    np.testing.assert_array_equal(la.matmul(a, b), expected)

    # A single off-grid entry in either input must disable plain FMA.
    # Cancellation hides a small contribution if it is rounded away.
    a.fill(0)
    b.fill(1)
    a[:, [0, 1, -1]] = [1, 1, -1]
    b[1, -1] = 2.**-60
    assert la.matmul(a, b)[-1, -1] == 2.**-60
    b.fill(1)
    a[-1, 1] = 2.**-60
    assert la.matmul(a, b)[-1, -1] == 2.**-60
    a.fill(1)
    b.fill(0)
    b[[0, 1, -1], :] = [[1], [-1], [2.**-60]]
    np.testing.assert_array_equal(la.matmul(a, b), 2.**-60)


@pytest.mark.parametrize("dtype,k", [(np.float32, 24), (np.float64, 25)])
@pytest.mark.parametrize("layout", ["padded", "transposed", "reversed"])
def test_short_gemm_panels(dtype, k, layout):
    # Include the final eight columns of a 16+8 split. The NaNs in
    # row padding must not enter a dot product or the grid test.
    m, n = 16, 24
    a = np.full((m, k + 3), np.nan, dtype)[:, :k]
    if layout == "padded":
        b = np.full((k, n + 5), np.nan, dtype)[:, :n]
    else:
        b = np.full((n, k + 5), np.nan, dtype)[:, :k].T
        if layout == "reversed":
            b = b[:, ::-1]
    rng = np.random.default_rng(517)
    a[:] = rng.integers(-32, 33, size=a.shape)
    b[:] = rng.integers(-32, 33, size=b.shape)
    np.testing.assert_array_equal(la.matmul(a, b), a.astype("i8") @ b.astype("i8"))
    np.testing.assert_array_equal(la.matmul(b.T, b), b.T.astype("i8") @ b.astype("i8"))

    # Break the grid in the last column. Rounding the first two
    # products as a single double would erase the entire result.
    a.fill(1)
    b.fill(0)
    b[0], b[-1] = 1, -1
    b[1, -1] = 2.**-65
    result = la.matmul(a, b)
    np.testing.assert_array_equal(result[:, -1], 2.**-65)
    assert not result[:, :-1].any() and not np.signbit(result[:, :-1]).any()
    b[1, -1] = np.nan
    result = la.matmul(a, b)
    assert np.isnan(result[:, -1]).all() and not result[:, :-1].any()


@pytest.mark.parametrize("wide", [False, True])
def test_multiple_gemm_slabs(wide):
    if not core.fma_enabled:
        pytest.skip("packed workspace requires FMA")
    # Either packed input alone exceeds the 24 MiB scratch budget.
    m, k, n = (5, 8192, 389) if wide else (389, 8192, 5)
    a = np.ones((m, k))
    b = np.ones((k, n))
    a[-1] = 0
    b[:, -1] = 0
    if wide:
        b[:, 320:] = 0
    else:
        a[352:] = 0
    expected = k * a[:, :1] * b[:1, :]
    np.testing.assert_array_equal(la.matmul(a, b), expected)
    a[-1, -1] = 0.5
    b[-1, -1] = 0.25
    expected[-1, :] = 0.5 * b[-1, :]
    expected[:, -1] = 0.25 * a[:, -1]
    np.testing.assert_array_equal(la.matmul(a, b), expected)


@pytest.mark.parametrize("k", [32, 129, 1025])
def test_binary32_grid_midpoints(k):
    # Halfway from 1 and halfway from its odd successor, plus an exact
    # cancellation. Both input grids have fewer than 16 significant bits.
    a = np.zeros((11, k), dtype=np.float32)
    b = np.zeros((k, 19), dtype=np.float32)
    a[:, 0], a[:, -1] = 1, 2.**-12
    b[0] = 1
    b[-1, 0::2] = 2.**-12
    b[-1, 1::2] = 3 * 2.**-12
    a[-1, 1], b[1] = -1, 1
    a[-1, -1] = 0
    c = la.matmul(a, b)
    np.testing.assert_array_equal(c[:-1, 0::2], 1)
    np.testing.assert_array_equal(c[:-1, 1::2], 1 + 2 * np.finfo(np.float32).eps)
    assert not c[-1].any() and not np.signbit(c[-1]).any()
    a.fill(0)
    b.fill(0)
    a[:, -1] = -np.finfo(np.float32).smallest_subnormal
    b[-1] = 0.5
    z = la.matmul(a, b)
    assert not z.any() and np.signbit(z).all()


@pytest.mark.parametrize("m,k,n,exponent", [
    (96, 128, 96, -449), (99, 129, 103, 0), (133, 513, 129, 449),
    (97, 1024, 127, 0), (105, 1025, 131, 0),
])
def test_paired_gemm(m, k, n, exponent):
    # Every coefficient is an integer with at most 52 bits. Python integer
    # products make an independent reference, including the final odd term.
    rng = np.random.default_rng(117 + k)
    x = rng.integers(-(2**52 - 1), 2**52, size=(m, k))
    y = rng.integers(-(2**52 - 1), 2**52, size=(k, n))
    x[-1, :] = 2**52 - 1
    y[:, -1] = 2**52 - 1
    x[0, :] = -x[-1]
    y[:, 0] = -y[:, -1]
    a = np.ldexp(x.astype(float), exponent - 52)
    b = np.ldexp(y.astype(float), exponent - 52)
    result = la.matmul(a, b)
    for i in (0, 1, 31, 32, m - 2, m - 1):
        for j in (0, 1, 15, 16, 63, 64, n - 2, n - 1):
            total = sum(int(u) * int(v) for u, v in zip(x[i], y[:, j], strict=True))
            assert result[i, j] == math.ldexp(float(total), 2 * exponent - 104)


def test_paired_gemm_cancellation_and_late_rejection():
    # A single low bit in the last panel must survive both the grid
    # decision and the replay of a value close to a rounding boundary.
    a = np.zeros((99, 515))
    b = np.zeros((515, 131))
    a[:, 0], b[0] = 0.5, 0.5
    a[:, 1], b[1] = 2.**-27, 2.**-28
    a[-1, -3], b[-3, -1] = 2.**-52, 2.**-52
    a[-2, 1], b[1, -2] = 0., 0.
    a[-2, -2], b[-2, -2] = -0.5, 0.5
    up = np.nextafter(0.25, 1.)
    for left, right in [(52, 52), (54, 52), (52, 54), (52, 52)]:
        a[-1, -3], b[-3, -1] = 2.**-left, 2.**-right
        c = la.matmul(a, b)
        assert c[0, 0] == 0.25 and c[-1, -1] == up
        assert c[-2, -2] == 0 and not np.signbit(c[-2, -2])


@pytest.mark.parametrize("sign", [-1., 1.])
def test_paired_gemm_full_precision_same_sign(sign):
    rng = np.random.default_rng(116)
    a = sign * rng.random((111, 323))
    b = sign * rng.random((323, 107))
    a[-1, -2], b[-2, -1] = sign * 2.**-53, sign * (1 - 2.**-53)
    c = la.matmul(a, b)
    for i in (0, 7, 32, 110):
        for j in (0, 15, 16, 106):
            x = np.ldexp(a[i], 53).astype(np.int64)
            y = np.ldexp(b[:, j], 53).astype(np.int64)
            total = sum(int(u) * int(v) for u, v in zip(x, y, strict=True))
            assert c[i, j] == math.ldexp(float(total), -106)


@pytest.mark.parametrize("k", [128, 513, 1024, 1025, 2049])
def test_panel_scales_and_mixed_grids(k):
    # Interleave 52-bit inputs with unrelated row and column exponents.
    # One incompatible group on either side must not change its neighbors.
    rng = np.random.default_rng(k + 5)
    m, n = 101, 115
    x = rng.integers(1 - 2**52, 2**52, size=(m, k))
    y = rng.integers(1 - 2**52, 2**52, size=(k, n))
    u = rng.integers(-449, 451, m)
    v = rng.integers(-449, 451, n)
    u[[0, -1]] = v[[0, -1]] = [-449, 450]
    a = np.ldexp(x.astype(float), u[:, None] - 52)
    b = np.ldexp(y.astype(float), v - 52)
    for dirty in (False, True):
        if dirty:
            a[15, -1] = np.ldexp(1., int(u[15]) - 60)
            b[-2, 33] = np.ldexp(-1., int(v[33]) - 61)
        c = la.matmul(a, b)
        for i in (0, 7, 8, 15, 16, 31, 32, 100):
            for j in (0, 15, 16, 32, 33, 47, 48, 114):
                if dirty and (i == 15 or j == 33):
                    assert c[i, j] == la.dot(a[i], b[:, j])
                else:
                    total = sum(int(s) * int(t) for s, t in zip(x[i], y[:, j], strict=True))
                    assert c[i, j] == math.ldexp(float(total), int(u[i] + v[j]) - 104)


@pytest.mark.parametrize("bits", [(9, 34), (34, 9), (10, 34), (17, 26)])
def test_asymmetric_exact_budget(bits):
    rng = np.random.default_rng(173)
    p, q = bits
    x = rng.integers(1 - 2**p, 2**p, (99, 1024))
    y = rng.integers(1 - 2**q, 2**q, (1024, 113))
    x[0, :], y[:, 0] = 2**p - 1, 2**q - 1
    # The (10,34) case exceeds the budget. Its first dot product
    # loses low bits with plain FMA before the last term arrives.
    x[0, -1] = 1
    a = np.ldexp(x.astype(float), 32 - p)
    b = np.ldexp(y.astype(float), -32 - q)
    expected = np.ldexp((x @ y).astype(float), -p - q)
    np.testing.assert_array_equal(la.matmul(a, b), expected)


def test_scaled_panel_replay_and_reuse():
    a = np.zeros((99, 257))
    b = np.zeros((257, 131))
    a[:, 0], a[:, 1] = 2.**300, -2.**300
    b[0], b[1] = 2.**-300, 2.**-300
    a[:, -1], b[-1] = 2.**290, 2.**-300
    for tiny in (-math.ulp(0.), 2.**290):
        a[9, -1], b[-1, 34] = tiny, 0.5
        c = la.matmul(a, b)
        assert c[9, 34] == tiny * 0.5
        assert np.signbit(c[9, 34]) == (tiny < 0)
        assert c[-1, -1] == 2.**-10
        assert c[8, 34] == 2.**289


@pytest.mark.parametrize("k,p,q", [
    (128, 15, 12), (129, 12, 15), (255, 12, 12), (256, 8, 9),
    (257, 15, 11), (513, 11, 13), (1025, 14, 13),
    (257, 16, 10), (513, 14, 14), (257, 15, 15), (513, 20, 11),
    (511, 29, 10), (512, 10, 29), (513, 30, 12), (513, 12, 30),
    (257, 31, 10), (513, 13, 29), (257, 16, 16),
])
def test_fixed_panel_limits(k, p, q):
    # Include worst-case signed partial sums, odd depth and both sides
    # of the signed 16-bit and 32-bit eligibility limits.
    rng = np.random.default_rng(37 + k)
    m, n = 101, 113
    x = rng.integers(1 - 2**p, 2**p, (m, k))
    y = rng.integers(1 - 2**q, 2**q, (k, n))
    x[0], x[1], x[-1] = 2**p - 1, 1 - 2**p, 0
    y[:, 0], y[:, -1] = 2**q - 1, 1 - 2**q
    x[-1, -1] = 1
    u = rng.integers(-449, 451, (m, 1))
    v = rng.integers(-449, 451, (1, n))
    u[:2, 0], v[0, [0, -1]] = [-449, 450], [-449, 450]
    a = np.ldexp(x.astype(float), u - p)
    b = np.ldexp(y.astype(float), v - q)
    # k * 2**(p+q) fits in int64 and converts exactly to binary64.
    expected = np.ldexp((x @ y).astype(float), u + v - p - q)
    np.testing.assert_array_equal(la.matmul(a, b), expected)
    # A single non-grid value must leave the uncompressed inputs intact.
    a[9, -1] = np.ldexp(1., int(u[9, 0]) - 60)
    out = la.matmul(a, b)
    np.testing.assert_array_equal(out[10:], expected[10:])
    assert out[9, 16] == la.dot(a[9], b[:, 16])


@pytest.mark.parametrize("k,p,q", [(129, 23, 23), (257, 22, 23), (513, 24, 25),
                                   (1025, 25, 24), (2049, 20, 27)])
def test_exact_chunk_merges(k, p, q):
    rng = np.random.default_rng(k + p)
    x = rng.integers(1 - 2**p, 2**p, (99, k))
    y = rng.integers(1 - 2**q, 2**q, (k, 113))
    x[0], x[1], y[:, 0] = 2**p - 1, 1 - 2**p, 2**q - 1
    # Exact cancellation across blocks plus a last-unit perturbation.
    x[-1] = 0
    x[-1, [0, k - 2]] = [2**p - 1, 1 - 2**p]
    x[-2] = x[-1]
    x[-2, -1] = 1
    u = rng.integers(-449, 451, (99, 1))
    v = rng.integers(-449, 451, (1, 113))
    a = np.ldexp(x.astype(float), u - p)
    b = np.ldexp(y.astype(float), v - q)
    # In these cases all integer prefixes fit in int64, but the dot
    # products need up to 60 bits before the one final rounding.
    expected = np.ldexp((x @ y).astype(float), u + v - p - q)
    result = la.matmul(a, b)
    assert result.tobytes() == expected.tobytes()


@pytest.mark.parametrize("k", [511, 512, 513, 1025, 2049, 8193, 16384, 16385])
def test_adaptive_residual_and_midpoint(k):
    # An exact midpoint between even and odd significands, a subnormal
    # nudge across it, and exact cancellation across the last boundary.
    a = np.zeros((9, k))
    b = np.ones((k, 19))
    a[:, 0], a[:, k // 2], a[:, -1] = 1., 2.**-53, math.ulp(0.)
    b[-1, ::2] = 0
    a[-1, k // 2], a[-1, -1] = 0., -1.
    c = la.matmul(a, b)
    np.testing.assert_array_equal(c[:-1, ::2], 1.)
    np.testing.assert_array_equal(c[:-1, 1::2], math.nextafter(1., 2.))
    assert not c[-1, 1::2].any() and not np.signbit(c[-1, 1::2]).any()


def test_general_rows_late_exception_and_reuse():
    rng = np.random.default_rng(717)
    a = rng.standard_normal((104, 513))
    b = rng.standard_normal((513, 273))
    regular = la.matmul(a, b)
    for i in (0, 7, 32, 103):
        for j in (0, 15, 16, 31, 32, 255, 272):
            assert regular[i, j] == la.dot(a[i], b[:, j])
    # Both initial samples stay ordinary. A late NaN and very wide
    # exponents must be seen by the complete input scan.
    last = a[-1, -1]
    for value in (math.nan, 2.**400):
        a[-1, -1] = value
        c = la.matmul(a, b)
        np.testing.assert_array_equal(c[:-1], regular[:-1])
        if math.isnan(value):
            assert np.isnan(c[-1]).all()
        else:
            assert c[-1, -1] == la.dot(a[-1], b[:, -1])
    a[-1, -1] = last
    assert la.matmul(a, b).tobytes() == regular.tobytes()


@pytest.mark.parametrize("bits", [25, 35, 36, 37])
def test_paired_exact_low_part(bits):
    rng = np.random.default_rng(203 + bits)
    x = rng.integers(1 - 2**bits, 2**bits, (97, 257))
    y = rng.integers(1 - 2**bits, 2**bits, (257, 99))
    x[0], y[:, 0] = 2**bits - 1, 1 - 2**bits
    c = la.matmul(np.ldexp(x.astype(float), -bits), np.ldexp(y.astype(float), -bits))
    for i in (0, 7, 32, 96):
        for j in (0, 15, 16, 98):
            total = sum(int(u) * int(v) for u, v in zip(x[i], y[:, j], strict=True))
            assert c[i, j] == math.ldexp(float(total), -2 * bits)


def test_read_only_left_grid_and_rejection():
    rng = np.random.default_rng(612)
    a = rng.uniform(-1, 1, (104, 512))
    b = rng.uniform(-1, 1, (512, 273))
    for value in (a[-1, -1], 2.**-60, 1.):
        a[-1, -1] = value
        before = a.tobytes()
        c = la.matmul(a, b)
        assert a.tobytes() == before
        for i in (0, 31, 32, 103):
            for j in (0, 15, 16, 255, 272):
                assert c[i, j] == la.dot(a[i], b[:, j])


@pytest.mark.parametrize("k", [255, 256, 257, 511, 512, 513])
def test_float_depth_boundary_rounding(k):
    a = np.zeros((33, k), dtype=np.float32)
    b = np.ones((k, 67), dtype=np.float32)
    # Opposite signs spanning depth boundaries, with a half-ULP tie and
    # one tiny non-grid term that must survive a scalar replay.
    a[:, 0], a[:, 1], a[:, -1] = 1, 2.**-24, np.finfo(np.float32).smallest_subnormal
    b[-1, ::2] = -1
    a[-1, 2], a[-1, 1] = -1, 0
    c = la.matmul(a, b)
    np.testing.assert_array_equal(c[:-1, ::2], 1.)
    np.testing.assert_array_equal(c[:-1, 1::2], np.nextafter(np.float32(1), np.float32(2)))
    np.testing.assert_array_equal(c[-1], b[-1] * np.finfo(np.float32).smallest_subnormal)


@pytest.mark.parametrize("depth, cols", [(256, 96), (512, 112), (2048, 112), (2049, 128), (4097, 129)])
def test_gemm_full_panels_and_stripes(depth, cols):
    rng = np.random.default_rng(142 + depth)
    a = rng.normal(size=(96, depth))
    b = rng.normal(size=(depth, cols))
    # Cancellation across two stripes and a term outside the first panels.
    a[0, :] = 1.
    b[:, -1] = 0.
    b[0, -1], b[-2, -1], b[-1, -1] = 1., -1., 2.**-100
    for unit in (False, True):
        if unit:
            a = rng.uniform(-1, 1, size=a.shape)
            b = rng.uniform(-1, 1, size=b.shape)
            b[-1, -1] = 2.**-80  # Reject a provisional unit-grid proof.
        out = la.matmul(a, b)
        for i, j in ((0, cols - 1), (7, 15), (95, cols - 1)):
            ref = sum(Fraction(x) * Fraction(y) for x, y in zip(a[i], b[:, j]))
            assert out[i, j] == float(ref)
    b[-1, -1] = np.nan
    out = np.asarray(la.matmul(a, b))
    assert np.isnan(out[:, -1]).all() and np.isfinite(out[:, :-1]).all()


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("simd", ["scalar", "auto"])
def test_single_term_products(dtype, simd):
    # A row may repeat a previous selection or select nothing. The
    # transposed problem exercises one or zero entries per right column.
    rng = np.random.default_rng(73102)
    m, k, n = 18, 23, 27
    a = np.zeros((m, k), dtype=dtype)
    a[np.arange(m-1), np.arange(m-1) % 11] = rng.normal(size=m-1)
    b = rng.normal(size=(k, n)).astype(dtype)
    a[0, 0] = -.5
    b[0, :3] = (dtype(0), dtype(-0.), np.finfo(dtype).smallest_subnormal)
    b[1, 3] = np.finfo(dtype).max
    a[1, 1] = 2.

    def verify(x, y):
        z = np.zeros((x.shape[0], y.shape[1]), dtype=dtype)
        for i, row in enumerate(x):
            for j, col in enumerate(y.T):
                z[i, j] = la.dot(row, col)
        out = np.full((x.shape[0], 2*y.shape[1]), -11., dtype=dtype)
        view = out[:, ::2]
        assert la.matmul(x, y, out=view) is view
        np.testing.assert_array_equal(view, z)
        np.testing.assert_array_equal(np.signbit(view[z == 0]), np.signbit(z[z == 0]))
        np.testing.assert_array_equal(out[:, 1::2], dtype(-11))
        np.testing.assert_array_equal(la.matmul(x, y), z)
        return z

    with core.execution(simd=simd), np.errstate(all="ignore"):
        z = verify(a, b)
        assert not np.signbit(z[0, :2]).any() and np.signbit(z[0, 2])
        verify(b.T.copy(), a.T.copy())
        verify(a[:, :1].copy(), b[:1])
        # A value in the last row invalidates the tentative selection.
        a[-1, -2:] = 1
        verify(a, b)
        verify(b.T.copy(), a.T.copy())
        a[-1, -1] = 0
        # Structural zeros still participate in multiplication by Inf.
        b[-1, -1] = np.inf
        assert np.isnan(verify(a, b)[:, -1]).all()
        verify(b.T.copy(), a.T.copy())
        b[0, -1] = -np.inf
        verify(a[:, :1].copy(), b[:1])
