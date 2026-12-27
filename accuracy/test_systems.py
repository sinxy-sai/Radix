"""Independent rational references for systems, vector operations and complex arithmetic."""

import math

import gmpy2 as g
import numpy as np
import pytest

from radix import complex as cx, core, linalg


def rational_system(a, b, dtype):
    """Forward elimination and back-substitution in Q, with exact input conversion."""
    n, cols = b.shape
    system = [[g.mpq(float(t)) for t in row] for row in np.column_stack((a, b))]
    determinant = g.mpq(1)
    for k in range(n):
        pivot = max(range(k, n), key=lambda i: abs(system[i][k]))
        if pivot != k:
            system[k], system[pivot] = system[pivot], system[k]
            determinant = -determinant
        diagonal = system[k][k]
        if not diagonal:
            return 0, None
        determinant *= diagonal
        for i in range(k+1, n):
            multiple = system[i][k] / diagonal
            for j in range(k+1, n+cols):
                system[i][j] -= multiple * system[k][j]
    x = [[g.mpq(0)] * cols for _ in range(n)]
    for i in reversed(range(n)):
        for j in range(cols):
            product = sum(system[i][k] * x[k][j] for k in range(i+1, n))
            x[i][j] = (system[i][n+j] - product) / system[i][i]
    with g.ieee(np.finfo(dtype).bits):
        result = np.asarray([[float(g.mpfr(v)) for v in row] for row in x], dtype=dtype)
    with g.ieee(64):
        return float(g.mpfr(determinant)), result


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_rational_systems(dtype):
    rng = np.random.default_rng(751)
    eps = np.finfo(dtype).eps
    for n in (2, 3, 4, 7, 11, 16):
        for _ in range(8):
            a = rng.uniform(-1, 1, (n, n)).astype(dtype)
            a += np.eye(n, dtype=dtype) * n
            a = a[rng.permutation(n)]
            b = rng.uniform(-1, 1, (n, 3)).astype(dtype)
            refdet, x = rational_system(a, b, dtype)
            for simd in ("auto", "scalar"):
                with core.execution(simd=simd):
                    factor = linalg.lu_factor(a)
                    got = factor.solve(b)
                assert factor.det() == pytest.approx(refdet, rel=8e-15)
                np.testing.assert_allclose(got, x, atol=2*eps*np.max(np.abs(x)), rtol=eps)


@pytest.mark.parametrize("n", (2, 3, 5, 9, 16, 24))
def test_one_ulp_from_singular(n):
    rng = np.random.default_rng(114 + n)
    a = rng.integers(-4, 5, (n, n)).astype("f8") + 10*n*np.eye(n)
    a[0, -1] = 1
    a[-1] = 3 * a[0]
    b = rng.normal(size=(n, 4))
    b[:, 1] = np.ldexp(b[:, 1], -1022)
    # Repeated rows and columns are perturbed in both directions. Compare
    # the actual rounded result against rational elimination, bit for bit.
    for direction in (0., math.inf):
        for t in (a, a.T):
            h = t.copy()
            h[-1, -1] = np.nextafter(h[-1, -1], direction)
            assert linalg.lu_factor(t).singular
            for scale in (False, True):
                y = h.copy()
                if scale:
                    y[0] *= 2.**700
                    y[-1] *= 2.**-700
                d, x = rational_system(y, b, np.float64)
                f = linalg.lu_factor(y)
                assert not f.singular and f.det() == d
                np.testing.assert_array_equal(f.solve(b), x)
                _, x = rational_system(y, np.eye(n), np.float64)
                np.testing.assert_array_equal(f.inv(), x)


@pytest.mark.parametrize("n, ill_conditioned", [(25, False), (32, True), (40, False), (40, True)])
def test_refinement_mixed_columns(n, ill_conditioned):
    # Mixed scale, an exact zero, a column with a basis-vector solution,
    # and columns that land on opposite sides of the SIMD boundary.
    rng = np.random.default_rng(n*5 + 3*ill_conditioned)
    a = rng.integers(-15, 16, (n, n)).astype("f8") + (20*n)*np.eye(n)
    b = rng.normal(size=(n, 13))
    b[:, 0] = 0
    b[:, 3] = np.ldexp(b[:, 3], -950)
    b[:, 5] = np.ldexp(b[:, 5], 740)
    b[:, 8] = a[:, 1]
    if ill_conditioned:
        # A smaller backward residual need not imply a smaller forward
        # error. The last row of the exact inverse contains many zeros.
        a[-1] = a[1] + a[3]
        a[-1, -1] += 2.**-11
    _, ref = rational_system(a, np.column_stack((b, np.eye(n))), np.float64)
    finite_nonzero = ref != 0
    for simd in ("auto", "avx2", "scalar"):
        with core.execution(simd=simd):
            f = linalg.lu_factor(a)
            got = np.column_stack((f.solve(b), f.inv()))
            # Repacking other columns must preserve the original order
            # of dependencies and the accumulator used by this column.
            repeated = np.repeat(b[:, 8:9], b.shape[1], axis=1)
            np.testing.assert_array_equal(got[:, 8], f.solve(repeated)[:, 8])
        np.testing.assert_array_max_ulp(got[finite_nonzero], ref[finite_nonzero], maxulp=1)
        assert np.max(np.abs(got[~finite_nonzero])) <= (1e-22 if ill_conditioned else 1e-44)
        np.testing.assert_array_equal(got[:, 0], 0)


def test_cholesky_pivot_sign_and_rounding():
    # The last Schur complement is precisely one ulp, zero or negative.
    with g.context(precision=384):
        for v in (2., 7., 23., 2.**-900, 2.**900):
            low, high = np.nextafter(v, 0.), np.nextafter(v, np.inf)
            for w in (v, low):
                with pytest.raises(linalg.LinAlgError):
                    linalg.cholesky([[v, v], [v, w]])
            r, d = float(g.sqrt(v)), float(g.sqrt(g.mpfr(float(high)) - v))
            np.testing.assert_array_equal(linalg.cholesky([[v, v], [v, high]]), [[r, 0], [r, d]])

@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_two_column_spectrum(dtype):
    """Use an exact Gram determinant so the small root cannot lose the rank."""
    rng = np.random.default_rng(4501)
    f = np.finfo(dtype)
    for n in (2, 3, 17, 32, 65):
        for trial in range(40):
            a = rng.uniform(-1., 1., (n, 2)).astype(dtype)
            if trial % 4 == 0:
                a[:, 1] = a[:, 0] * dtype(.375)
            if trial % 4 == 1:
                a[:, 1] = -a[:, 0]
                a[-1, 1] = np.nextafter(a[-1, 1], dtype(1.))
            if trial % 4 == 2:
                a[:, 0] = np.ldexp(a[:, 0], f.maxexp - 1)
                a[:, 1] = np.ldexp(a[:, 1], f.minexp)
            if trial % 4 == 3:
                a = np.ldexp(a, rng.integers(f.minexp - f.nmant, f.maxexp, (n, 2)))
            x, y = ([g.mpq(float(t)) for t in col] for col in a.T)
            p, q = (sum(t*t for t in col) for col in (x, y))
            r = sum(v*w for v, w in zip(x, y, strict=True))
            det = p*q - r*r
            with g.context(precision=512):
                large = g.sqrt((g.mpfr(p+q) + g.sqrt(g.mpfr((p-q)**2 + 4*r*r))) / 2)
                small = g.sqrt(g.mpfr(det))/large
                with g.ieee(f.bits):
                    expected = np.array([float(+large), float(+small)], dtype=dtype)
            values = linalg.svdvals(a)
            np.testing.assert_array_max_ulp(values, expected, maxulp=8)
            assert linalg.matrix_rank(a, rcond=0.) == 1 + int(det != 0)


def exact_complex_dot(x, y, conjugate=False):
    """Round the exact sums of products once, including halfway subnormals."""
    re = im = g.mpq(0)
    for u, v in zip(x.flatten(), y.flatten(), strict=True):
        a, b, c, d = (g.mpq(float(z)) for z in (u.real, u.imag, v.real, v.imag))
        if conjugate:
            b = -b
        re += a*c-b*d
        im += a*d+b*c
    with g.ieee(np.finfo(x.dtype).bits):
        return x.dtype.type(complex(float(g.mpfr(re)), float(g.mpfr(im))))


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_exact_complex_products(dtype):
    rng = np.random.default_rng(80161)
    info = np.finfo(dtype)
    word = "u4" if dtype == np.complex64 else "u8"

    def compare(result, reference):
        np.testing.assert_equal(np.array([result], dtype).view(word), np.array([reference], dtype).view(word))

    for k in (3, 7, 48, 53, 128, 2051):
        a = (rng.normal(size=(7, k)) + 1j*rng.normal(size=(7, k))).astype(dtype)
        b = (rng.normal(size=(k, 13)) + 1j*rng.normal(size=(k, 13))).astype(dtype)
        ordinary = cx.matmul(a,b)
        for i, j in ((0,0), (3,3), (6,12)):
            x, y = a[i], b[:,j].copy()
            target = exact_complex_dot(x, y)
            compare(ordinary[i,j], target)
            compare(cx.dot(x,y), target)
            compare(cx.vdot(x,y), exact_complex_dot(x, y, True))
        a[0] = a[1] = a[2] = b[:,0] = b[:,1] = b[:,2] = 0
        a[0,:3] = [1, info.eps/2, info.smallest_subnormal]
        b[:3,0] = [1+1j] * 3
        a[1,:3] = [complex(info.max, -info.max), 1+3j, complex(-info.max, info.max)]
        b[:3,1] = [2+3j, 1-1j, 2+3j]
        a[2,0] = complex(-info.smallest_subnormal, info.smallest_subnormal)
        b[0,2] = .5
        result = cx.matmul(a,b)
        for j in range(3):
            x, y = a[j], b[:,j].copy()
            target = exact_complex_dot(x, y)
            compare(result[j,j], target)
            compare(cx.dot(x,y), target)
            compare(cx.vdot(x,y), exact_complex_dot(x, y, True))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_mean_exact_rationals(dtype):
    from radix import tensor

    rng = np.random.default_rng(127)
    f = np.finfo(dtype)
    with g.ieee(f.bits):
        for n in (3, 17, 128, 513):
            rows = rng.uniform(-1, 1, (64, n)).astype(dtype)
            rows[32:] = np.ldexp(rows[32:], rng.integers(f.minexp - f.nmant, f.maxexp, (32, n)))
            expected = np.array([float(g.mpfr(sum(g.mpq(float(t)) for t in row)/n))
                                 for row in rows], dtype=dtype)
            for mode in ("auto", "scalar"):
                with core.execution(simd=mode):
                    got = tensor.mean(rows, 1, device="cpu")
                np.testing.assert_array_equal(got.view(f"u{f.bits//8}"), expected.view(f"u{f.bits//8}"))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_column_rounding(dtype):
    from radix import tensor

    rng = np.random.default_rng(422)
    f = np.finfo(dtype)
    target = g.ieee(f.bits)
    for n, width in ((9, 129), (128, 83), (513, 67), (2053, 64), (16384, 16)):
        x = rng.uniform(-16., 16., (n, width)).astype(dtype)
        # Exercise both the fixed-grid gate and a replay after cancellation.
        x[:, ::4] *= 2
        x[:, 1::4] = np.ldexp(x[:, 1::4], rng.integers(
            f.minexp - f.nmant, f.maxexp - 4, x[:, 1::4].shape))
        x[1::2, 2::4] = -x[:n-1:2, 2::4]
        x[0, 3::4] = f.smallest_subnormal
        expected = []
        with g.context(precision=4608):
            for col in x.T:
                terms = [g.mpfr(float(v)) for v in col]
                total = g.fsum(terms)
                squares = g.fsum([v*v for v in terms])
                with g.context(target):
                    expected.append((float(+total), float(total/n), float(g.sqrt(squares))))
        for mode in ("auto", "avx2"):
            with core.execution(simd=mode):
                for op, ref in zip((tensor.sum, tensor.mean, tensor.norm), np.asarray(expected, dtype).T,
                                   strict=True):
                    got = op(x, axis=0, device="cpu")
                    bits = f"u{f.bits//8}"
                    np.testing.assert_array_equal(got.view(bits), ref.view(bits), err_msg=op.__name__)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_complex_division_exact_rationals(dtype):
    rng = np.random.default_rng(73129)
    f = np.finfo(dtype)
    real = np.float32 if dtype == np.complex64 else np.float64
    data = rng.uniform(-1, 1, (2, 12289, 2)).astype(real)
    data[:, 4096:8192] = np.ldexp(data[:, 4096:8192], rng.integers(
        max(-200, f.minexp), min(200, f.maxexp), (2, 4096, 2)))
    data[:, 8192:] = np.ldexp(data[:, 8192:], rng.integers(f.minexp - f.nmant, f.maxexp,
                                                           data[:, 8192:].shape))
    # Near cancellation and numerators/denominators outside the target range.
    data[0, :4096:3, 0] = np.nextafter(data[1, :4096:3, 0], real(1))
    data[0, :4096:3, 1] = data[1, :4096:3, 1]
    u, m = f.smallest_subnormal, f.max
    data[:, :5] = [[(m, m), (u, -u), (m, -m), (u, -u), (-u, m)],
                   [(m, u), (u, m), (m, m), (u, u), (m, -m)]]
    x, y = data.view(dtype).reshape(2, -1)
    y[y == 0] = 1
    ref = np.empty_like(x)
    with g.ieee(f.bits):
        for j, (a, b) in enumerate(zip(x, y)):
            r, i, c, d = map(g.mpq, map(float, (a.real, a.imag, b.real, b.imag)))
            den = c*c + d*d
            ref[j] = complex(float(g.mpfr((r*c + i*d)/den)), float(g.mpfr((i*c - r*d)/den)))
    for mode in ("auto", "scalar"):
        with core.execution(simd=mode):
            actual = cx.divide(x,y,device="cpu")
            other = y.copy()
            cx.divide(x,other,out=other)
        np.testing.assert_array_equal(actual.view(real), ref.view(real))
        np.testing.assert_array_equal(actual.view("u1"), other.view("u1"))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_symmetric_pairs(dtype):
    """Both roots, including cancellation of nearly equal products, against MPFR."""
    rng = np.random.default_rng(8293)
    info = np.finfo(dtype)
    bound = info.maxexp - 1
    size = 512
    mantissas = rng.uniform(-1., 1., (size, 3))
    exponents = rng.integers(-bound, bound+1, (size, 3))
    # Mix unrelated exponents, well-scaled entries and one-ulp perturbations
    # to the repeated-row case. MPFR sees the exact rounded input entries.
    scaled = np.ldexp(mantissas, exponents)
    similar = np.ldexp(mantissas, exponents[:, :1])
    x = np.ldexp(rng.uniform(.5,1.,size), exponents[:, 0]).astype(dtype)
    perturbed = np.column_stack((x, x, np.nextafter(x, dtype(1.))))
    values = np.concatenate((scaled, similar, perturbed)).astype(dtype)
    expected, got = [], []
    with g.context(precision=4480):
        for a,b,d in values:
            got.append(linalg.eigvalsh(np.array([[a, b], [b, d]], dtype=dtype)))
            x,y,z = (g.mpfr(float(t)) for t in (a, b, d))
            center = (x+z)/2
            radius = g.sqrt(((x-z)/2)**2 + y*y)
            high = center + radius
            low = center - radius
            with g.ieee(info.bits):
                expected.append((float(+low),float(+high)))
    np.testing.assert_array_max_ulp(np.asarray(got), np.asarray(expected, dtype=dtype), maxulp=3)


@pytest.mark.parametrize("n", [31, 32, 65, 127, 128, 193])
def test_rank_one_exact_inverse(n):
    # Invert kI + u v^T by Sherman-Morrison in integer arithmetic.
    # Both numerator and denominator fit in 53 bits, so the only
    # rounding is one binary64 division. Change the row permutation
    # and the overall binade to exercise the correction error bound.
    rng = np.random.default_rng(n + 786)
    u = rng.choice([-3, -2, -1, 1, 2, 3], n)
    v = rng.choice([-2, -1, 1, 2], n)
    k = 12*n + 1
    eye = np.eye(n, dtype=np.int64)
    outer = np.outer(u, v)
    denom = k + u@v
    a = (k * eye + outer).astype(np.float64)
    truth = (denom * eye - outer) / (k * denom)
    perm = rng.permutation(n)
    for simd in ("auto", "avx2"):
        for exp in (-300, 0, 300):
            with core.execution(simd=simd, threads=4):
                actual = linalg.inv(np.ldexp(a[perm], exp))
            np.testing.assert_array_equal(actual, np.ldexp(truth[:, perm], -exp))


@pytest.mark.parametrize("n, exponent", [(32, 0), (63, -400), (192, 400), (257, 0), (512, -50)])
def test_rank_two_exact_inverse(n, exponent):
    # Woodbury reduces the inverse of kI + U V^T to a 2x2 integer
    # adjugate. Each operand of the final binary64 division is exact.
    rng = np.random.default_rng(317 + n)
    k = 96*n
    eye = np.eye(n, dtype=np.int64)
    u = rng.integers(1, 5, (n, 2), dtype=np.int64) * rng.choice([-1, 1], (n, 1))
    v = rng.integers(1, 5, (n, 2), dtype=np.int64) * rng.choice([-1, 1], (n, 1))
    (a, b), (c, d) = k*np.eye(2, dtype=np.int64) + v.T @ u
    det = a*d - b*c
    numerator = det*eye - u @ np.array([[d, -b], [-c, a]]) @ v.T
    denominator = k*det
    assert max(np.abs(numerator).max(), abs(denominator)) < 2**53
    permutation = rng.permutation(n)
    matrix = np.ldexp((k*eye + u @ v.T)[permutation].astype(np.float64), exponent)
    expected = np.ldexp(numerator[:, permutation] / denominator, -exponent)
    for simd in ("auto", "avx2"):
        with core.execution(simd=simd, threads=4):
            np.testing.assert_array_equal(linalg.inv(matrix).view("u8"), expected.view("u8"))


@pytest.mark.parametrize("n", [32, 33])
def test_mixed_magnitude_inverse(n):
    # A single near-zero entry of a column used to prevent certification
    # of corrections elsewhere in that column, including the scalar tail.
    rng = np.random.default_rng(0)
    signs = rng.choice([-1., 1.], size=(n, n))
    a = np.ldexp(signs, rng.integers(-64, -4, size=(n, n))) + 2*np.eye(n)
    _, ref = rational_system(a, np.eye(n), np.float64)
    for mode in ("auto", "avx2", "scalar"):
        with core.execution(simd=mode):
            np.testing.assert_array_equal(linalg.inv(a).view("u8"), ref.view("u8"))


def test_unequally_scaled_inverse():
    rng = np.random.default_rng(137)
    n = 32
    a = np.eye(n) + np.ldexp(rng.uniform(-1, 1, (n, n)), -49)
    a[::5, ::5] *= 2.**-30
    a = a[rng.permutation(n)]
    _, ref = rational_system(a, np.eye(n), np.float64)
    for mode in ("auto", "avx2", "scalar"):
        with core.execution(simd=mode):
            np.testing.assert_array_equal(linalg.inv(a).view("u8"), ref.view("u8"))
