"""The immediate CPU entries must match typed programs, including diagnostics."""
import gc
import inspect
import pickle

import numpy as np
import pytest

from radix import arithmetic as ar, core, elementary as el, linalg as la, tensor as t


@pytest.mark.parametrize("domain", [ar, el, la])
def test_public_callables(domain):
    for name in domain.__all__:
        fn = getattr(domain, name)
        if inspect.isclass(fn):
            continue
        assert fn.__module__ == domain.__name__, name
        assert fn.__name__ == fn.__qualname__ == name
        assert inspect.signature(fn) and fn.__doc__
        assert pickle.loads(pickle.dumps(fn)) is fn


def same_bits(actual, expected, dtype):
    bits = np.dtype(dtype).str.replace("f", "u")
    x, y = np.asarray(actual, dtype=dtype), np.asarray(expected, dtype=dtype)
    np.testing.assert_equal(np.isnan(x), np.isnan(y))
    np.testing.assert_equal(x.view(bits)[~np.isnan(y)], y.view(bits)[~np.isnan(y)])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("simd", ["auto", "avx2"])
def test_adjacent_page_offsets(dtype, simd):
    # Exact aliases are legal. Offsets separated by a whole number of
    # pages plus a few bytes are still disjoint, even with a short tail.
    n = 65539
    page = 4096 // np.dtype(dtype).itemsize
    stride = (n // page + 2) * page
    base = np.empty(3*stride, dtype=dtype)
    x, y = base[:n], base[stride:stride+n]
    x[:] = np.linspace(-2, 2, n)
    y[:] = np.linspace(1, 3, n)
    mask = x < .5
    with core.execution(simd=simd):
        for offset in (1, 7, 16, 32, page-1):
            z = base[2*stride+offset:2*stride+offset+n]
            for call, ref in ((ar.add, np.add), (ar.divide, np.divide), (ar.minimum, np.minimum)):
                assert call(x, y, out=z) is z
                same_bits(z, ref(x, y), dtype)
            assert ar.where(mask, x, y, out=z) is z
            same_bits(z, np.where(mask, x, y), dtype)
            z[:] = x
            assert ar.add(z, y, out=z) is z
            same_bits(z, x+y, dtype)


def floor_quotient(a, b, info):
    """Round a Python integer directly, including halfway cases above 2**digits."""
    u, v = float(a).as_integer_ratio()
    w, z = float(b).as_integer_ratio()
    q = (u * z) // (v * w)
    shift = max(0, q.bit_length() - info.nmant - 1)
    head, rest = divmod(abs(q), 1 << shift)
    if 2 * rest > 1 << shift or (2 * rest == 1 << shift and head & 1):
        head += 1
    value = head << shift
    if value.bit_length() > info.maxexp:
        value = np.inf
    return -value if q < 0 else value


def test_signatures_and_limits():
    assert str(inspect.signature(la.dot)) == "(a, b, *, device=None, out=None)"
    assert str(inspect.signature(el.atan2)) == "(y, x, *, out=None, device=None)"
    assert str(inspect.signature(ar.multiply_add)) == "(x, y, z, *, out=None, device=None)"
    before = la.gemm_backend()
    with core.execution(simd="scalar"):
        assert la.gemm_backend() == "scalar"
        with core.execution(simd="avx2"):
            assert la.gemm_backend() != "avx512"
        assert la.gemm_backend() == "scalar"
    assert la.gemm_backend() == before


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("simd", ["auto", "scalar"])
def test_direct_binary_scaling(dtype, simd):
    f = np.finfo(dtype)
    bits = np.uint32 if dtype is np.float32 else np.uint64
    rng = np.random.default_rng(9071)
    x = rng.integers(0, np.iinfo(bits).max, 8195, dtype=bits).view(dtype)
    x[:10] = [0., -0., np.inf, -np.inf, np.nan, f.smallest_subnormal, -f.tiny, f.max, -1., 1.]
    k = rng.integers(-2 * f.maxexp, 2 * f.maxexp, x.size, dtype="i4")
    k[10:14] = [-(2**31), 2**31-1, 1, -1]
    wider = k.astype("i8")
    wider[10:12] = [-(2**63), 2**63-1]
    with np.errstate(all="ignore"), core.execution(simd=simd):
        for exponent in (k, wider, 3, np.int32(-3), np.int64(4)):
            bounded = np.clip(np.asarray(exponent, "i8"), -4096, 4096).astype("i4")
            ref = np.ldexp(x, bounded)
            for op in (el.ldexp, el.scalbn):
                same_bits(op(x, exponent), ref, dtype)
                y = x.copy()
                assert op(y, exponent, out=y) is y
                same_bits(y, ref, dtype)
        m = x.copy()
        e = np.empty(x.shape, dtype="i4")
        a, b = el.frexp(m, out=(m, e))
        assert a is m and b is e
        same_bits(el.ldexp(m, e), x, dtype)
        same_bits(el.ldexp(x.reshape(5, -1), np.arange(5, dtype="i4")[:, None]),
                  np.ldexp(x.reshape(5, -1), np.arange(5, dtype="i4")[:, None]), dtype)
        assert el.ldexp(x[:0], wider[:0]).size == 0


@pytest.mark.parametrize("dtype", ["f4", "f8"])
def test_direct_products(dtype):
    rng = np.random.default_rng(1465)
    for m, k, n in ((0, 4, 33), (3, 0, 5), (5, 17, 0), (2, 1, 3),
                    (7, 9, 1), (12, 257, 23), (64, 96, 77), (129, 2, 32)):
        a = rng.normal(size=(m, k)).astype(dtype)
        b = rng.normal(size=(k, n)).astype(dtype)
        x = rng.normal(size=k).astype(dtype)
        for op, inputs in ((la.matmul, (a, b)), (la.matvec, (a, x)),
                           (la.sum, (x,)), (la.norm, (x,)), (la.dot, (x, x))):
            ref = op(*map(t.lazy, inputs)).eval(device="cpu")
            actual = op(*inputs)
            assert isinstance(actual, float if not np.shape(ref) else np.ndarray)
            same_bits(actual, ref, dtype)
            store = np.full(np.size(ref) + 2, -19, dtype)
            out = store[1:-1].reshape(np.shape(ref))
            assert op(*inputs, out=out) is out
            same_bits(out, ref, dtype)
            np.testing.assert_equal(store[[0, -1]], -19)
            if np.size(ref):
                with pytest.raises(TypeError):
                    op(*inputs, out=out.astype("f4" if dtype == "f8" else "f8"))
                out.flags.writeable = False
                with pytest.raises(ValueError):
                    op(*inputs, out=out)


@pytest.mark.parametrize("dtype", ["f4", "f8"])
def test_products_aliases_and_ownership(dtype):
    a = np.arange(16, dtype=dtype).reshape(4, 4)
    b = a.T.copy()
    ref = la.matmul(a, b)
    assert la.matmul(a, b, out=a) is a
    np.testing.assert_equal(a, ref)
    x = np.ones(4, dtype=dtype)
    expected = la.matvec(a, x)
    assert la.matvec(a, x, out=x) is x
    np.testing.assert_equal(x, expected)
    with pytest.raises(core.ShapeError):
        la.matvec(a, x, out=a[0])
    with pytest.raises(core.ShapeError):
        la.matmul(a, b, out=x)
    with pytest.raises(core.ShapeError):
        la.dot(a, b)
    view = la.matmul(a, b)[1:, ::-1]
    del x, a
    gc.collect()
    core.clear_cache()
    np.testing.assert_equal(view, la.matmul(ref, b)[1:, ::-1])


@pytest.mark.parametrize("dtype", ["f4", "f8"])
@pytest.mark.parametrize("simd", ["auto", "avx2"])
def test_transpose_products(dtype, simd):
    rng = np.random.default_rng(48612)
    with core.execution(simd=simd, threads=4):
        for n, k in ((31, 15), (32, 16), (49, 127), (65, 129), (131, 163), (144, 256)):
            raw = rng.normal(size=(n, k + 5)).astype(dtype)
            a = raw[:, :k]
            if k == 129:
                a[:, 0] = 0
                a[np.arange(n), np.arange(n)] += 1e4
            if k == 163:
                a[:] = np.rint(a * 8) / 8
            out = np.full((n, n), np.nan, dtype)
            assert la.matmul(a, a.T, out=out) is out
            same_bits(out, out.T, dtype)
            same_bits(la.matmul(a[:, ::-1], a[:, ::-1].T), out, dtype)
            same_bits(la.matmul(a.T.copy().T, a.T.copy()), out, dtype)
            for i in [0, 15, 16, n // 2, n - 1]:
                expected = [la.dot(a[i], row) for row in a]
                same_bits(out[i], expected, dtype)
            other = a.T.copy()
            other[-1, -1] += 128
            different = la.matmul(a, other)
            same_bits(different[:, :-1], out[:, :-1], dtype)
            same_bits(different[:, -1], [la.dot(row, other[:, -1]) for row in a], dtype)


@pytest.mark.parametrize("dtype", ["f4", "f8"])
def test_transpose_aliases_and_reversed_vector(dtype):
    a = np.arange(65*65, dtype=dtype).reshape(65, 65)
    expected = la.matmul(a.copy(), a.T.copy())
    before = a.copy()
    with pytest.raises(core.ShapeError):
        la.matmul(a, a.T, out=a)
    same_bits(a, before, dtype)
    assert la.matmul(a, a.T.copy(), out=a) is a
    same_bits(a, expected, dtype)
    y = np.arange(130, dtype=dtype)[::-2]
    z = np.empty_like(y)
    assert la.matvec(a[::-1, ::-1], y, out=z) is z
    same_bits(z, [la.dot(row.copy(), y.copy()) for row in a[::-1, ::-1]], dtype)
    same_bits(la.dot(y, y[::-1]), la.dot(y.copy(), y[::-1].copy()), dtype)


@pytest.mark.parametrize("dtype", ["f4", "f8"])
def test_signed_vector_reductions(dtype):
    rng = np.random.default_rng(398)
    info = np.finfo(dtype)
    for n in (0, 1, 7, 63, 64, 257, 32768, 32769):
        values = rng.normal(size=2*n).astype(dtype)
        if n > 4:
            values[:8:2] = info.max, info.smallest_subnormal, -info.max, -0.
        for x in (values[::-1], values[::-2], values[::2], np.broadcast_to(np.array(.75, dtype), (n,))):
            for operation, args in ((la.sum, (x,)), (la.norm, (x,)), (la.dot, (x, x[::-1]))):
                ref = operation(*(a.copy() for a in args))
                same_bits(operation(*args), ref, dtype)
                out = np.empty((), dtype)
                assert operation(*args, out=out) is out
                same_bits(out, ref, dtype)
                if x.size and x.flags.writeable:
                    with pytest.raises(core.ShapeError):
                        operation(*args, out=x[:1].reshape(()))
    special = np.array([np.nan, 1., -np.inf, 1.], dtype=dtype)[::2]
    assert la.norm(special) == np.inf and np.isnan(la.sum(special))


@pytest.mark.parametrize("dtype", ["f4", "f8"])
def test_strides_broadcast_and_midpoints(dtype):
    rng = np.random.default_rng(629)
    info = np.finfo(dtype)
    a = rng.normal(size=(16, 67)).astype(dtype)
    b = rng.normal(size=(67, 17)).astype(dtype)
    a[0] = 1
    b[:, 0] = 0
    b[:3, 0] = 1, info.eps / 2, info.smallest_subnormal
    for left in (a, a[::-1], a[:, ::-1], np.asfortranarray(a), np.broadcast_to(a[0], a.shape)):
        for right in (b, b[::-1], b[:, ::-1], np.asfortranarray(b),
                      np.broadcast_to(b[:, 0:1], b.shape)):
            expected = la.matmul(left.copy(), right.copy())
            same_bits(la.matmul(left, right), expected, dtype)
            same_bits(t.plan(t.lazy(left) @ right)(), expected, dtype)
    np.testing.assert_equal(la.matmul(a, b)[0, 0], np.dtype(dtype).type(1 + info.eps))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_real_vector_dispatch(dtype):
    f = np.finfo(dtype)
    edge = np.array([0., -0., .5, -.5, 1.5, -2.5, f.max, -f.max, f.smallest_subnormal,
                     -f.smallest_subnormal, np.inf, -np.inf, np.nan], dtype)
    x, y = (a.ravel() for a in np.meshgrid(edge, edge))
    z = np.resize(edge, x.size)
    for op, args in ((ar.fma, (x, y, z)), (ar.multiply_add, (x, y, z)), (el.hypot, (x, y)),
                     (ar.clip, (x, y, z)), (ar.rint, (x,)), (ar.negate, (x,)),
                     (ar.copysign, (x, y)), (ar.minimum, (x, y)), (ar.maximum, (x, y)),
                     (ar.fmin, (x, y)), (ar.fmax, (x, y)), (ar.nextafter, (x, y)),
                     (ar.floor_divide, (x, y)), (ar.remainder, (x, y)), (ar.ieee_remainder, (x, y))):
        with core.execution(simd="scalar"):
            ref = op(*args)
        same_bits(op(*args), ref, dtype)
        same_bits(op(*map(t.lazy, args)).eval(), ref, dtype)
        for j in range(len(args)):
            work = list(args)
            work[j] = args[j].copy()
            assert op(*work, out=work[j]) is work[j]
            same_bits(work[j], ref, dtype)
        dst = np.empty_like(x)
        scalar_args = (x, *(dtype(.5) for _ in args[1:]))
        assert op(*scalar_args, out=dst) is dst
        same_bits(dst, op(*np.broadcast_arrays(*scalar_args)), dtype)
    same_bits(ar.clip(x=x, lo=-.25, hi=.5), ar.clip(x, -.25, .5), np.float64)
    assert ar.add(x, 1.).dtype == np.float64
    assert ar.fma(x, dtype(1), dtype(0)).dtype == dtype
    np.testing.assert_equal(ar.negate([1j, 2]), [-1j, -2])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("simd", ["avx2", "auto"])
def test_ternary_rounding_and_broadcast(dtype, simd):
    # A single fused instruction keeps the product residual. Two
    # independently rounded operations lose it, even at a vector tail.
    eps = dtype(np.finfo(dtype).eps)
    factors = (dtype(1 + eps), dtype(1 - eps), dtype(-1))
    n = 16387
    with core.execution(simd=simd):
        for mask in range(7):
            args = [v if mask & (1 << j) else np.full(n, v, dtype)
                    for j, v in enumerate(factors)]
            for fn, want in ((ar.fma, -eps * eps), (ar.multiply_add, dtype(0))):
                ref = np.full(n, want, dtype)
                same_bits(fn(*args), ref, dtype)
                for j, x in enumerate(args):
                    if isinstance(x, np.ndarray):
                        work = args.copy()
                        work[j] = x.copy()
                        assert fn(*work, out=work[j]) is work[j]
                        same_bits(work[j], ref, dtype)
            clip_args = [v if mask & (1 << j) else np.linspace(-1, 1, n, dtype=dtype) + v
                         for j, v in enumerate(map(dtype, (.25, -.5, .5)))]
            with core.execution(simd="scalar"):
                ref = ar.clip(*clip_args)
            same_bits(ar.clip(*clip_args), ref, dtype)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_paired_decomposition_and_remainders(dtype):
    rng = np.random.default_rng(94574)
    f = np.finfo(dtype)
    edge = np.array([0., -0., .5, -.5, -1., 1.5, -2.5, 5., 8., f.max, -f.max, f.tiny,
                     f.smallest_subnormal, -f.smallest_subnormal, np.inf, -np.inf, np.nan], dtype)
    a, b = (v.ravel() for v in np.meshgrid(edge, edge))
    raw = rng.bytes(8192 * np.dtype(dtype).itemsize)
    x = np.concatenate((a, rng.normal(size=4096).astype(dtype), np.frombuffer(raw, dtype)))
    y = np.concatenate((b, rng.normal(size=4096).astype(dtype), np.frombuffer(raw, dtype)[::-1]))
    with np.errstate(all="ignore"):
        refs = [np.frexp(x), np.modf(x), np.divmod(x, y)]
        # Radix defines the otherwise unspecified exponent for NaN and infinity.
        refs[0][1][~np.isfinite(x)] = 0
        # A platform divmod can misround the quotient on wide exponent gaps.
        valid = np.isfinite(x) & np.isfinite(y) & (x != 0) & (y != 0)
        refs[2][0][valid] = [floor_quotient(a, b, f) for a, b in zip(x[valid], y[valid])]
        same_bits(ar.nextafter(x, y), np.nextafter(x, y), dtype)
        same_bits(ar.rint(x), np.rint(x), dtype)
    with core.execution(simd="scalar"):
        scalar = ar.ieee_remainder(x, y)
    same_bits(ar.ieee_remainder(x, y), scalar, dtype)
    for (fn, args), expected in zip(((el.frexp, (x,)), (el.modf, (x,)), (ar.divmod, (x, y))), refs):
        def check(got):
            for value, ref in zip(got, expected):
                assert value.dtype == ref.dtype
                if ref.dtype.kind == "i":
                    np.testing.assert_array_equal(value, ref)
                else:
                    same_bits(value, ref, dtype)

        check(fn(*args))
        with core.execution(simd="scalar"):
            check(fn(*args))
        lazy = fn(*map(t.lazy, args))
        check(t.evaluate(lazy))
        check(t.evaluate(lazy[::-1])[::-1])
        storage = tuple(np.empty_like(a) for a in expected)
        got = fn(*args, out=storage)
        check(got)
        assert all(a is b for a, b in zip(got, storage))
        live = x.copy()
        check(fn(live, *args[1:], out=(live, storage[1])))
        check(fn(*args, out=(None, storage[1])))
        with pytest.raises((TypeError, core.ShapeError)):
            fn(*args, out=(live, live))
        for shape in ((), (0,), (2, 2, 2)):
            z = np.ones(shape, dtype)
            assert all(np.shape(r) == shape for r in fn(*(z for _ in args)))
    for sign in (-1, 1):
        q, r = ar.divmod(x, dtype(sign * 2))
        same_bits(q, ar.floor_divide(x, dtype(sign * 2)), dtype)
        same_bits(r, ar.remainder(x, dtype(sign * 2)), dtype)
    assert el.frexp(-.25) == (-.5, -1)
    assert type(el.frexp(-.25)[1]) is int
    assert el.modf(-1.25) == (-.25, -1.)
    assert ar.divmod(7., -3.) == (-3., -2.)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_remainder_lane_repairs_with_crossed_outputs(dtype):
    f = np.finfo(dtype)
    rng = np.random.default_rng(7513)
    n = 4099
    with np.errstate(all="ignore"):
        # Exact halves, integer boundaries and their two immediate neighbors.
        k = rng.integers(-8192, 8192, n).astype(dtype)
        k[::2] += dtype(.5)
        y = np.ldexp(rng.uniform(-1., 1., n).astype(dtype),
                     rng.integers(f.minexp - f.nmant, f.maxexp, n))
        x = k * y
        x[::3] = np.nextafter(x[::3], dtype(np.inf))
        x[1::3] = np.nextafter(x[1::3], dtype(-np.inf))
    y[:8] = [0., -0., f.tiny, -f.smallest_subnormal, np.inf, -np.inf, np.nan, -3.]
    x[:8] = [1., -1., f.max, -f.max, 0., -0., -5., 6.]
    ops = (ar.fmod, ar.ieee_remainder, ar.floor_divide, ar.remainder)
    for a, b in ((x, y), (x, y[7:8]), (x[6:7], y)):
        with core.execution(simd="scalar"):
            expected = [op(a, b) for op in ops]
        for simd in ("auto", "avx2"):
            with core.execution(simd=simd):
                for op, ref in zip(ops, expected):
                    same_bits(op(a, b), ref, dtype)
                if a.size == b.size:
                    dividend, divisor = a.copy(), b.copy()
                    ar.divmod(dividend, divisor, out=(divisor, dividend))
                    same_bits(divisor, expected[2], dtype)
                    same_bits(dividend, expected[3], dtype)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_norm_midpoint(dtype):
    f = np.finfo(dtype)
    for odd in (0, 1):
        for n in (6, 7, 128, 4096, 65537):
            a = np.zeros(n, dtype)
            a[0] = 1 + odd * f.eps
            if dtype == np.float32:
                a[1:3] = 2.**-12
            else:
                a[1] = 2.**-26
            a[3:5] = [odd * f.eps, f.eps / 2]
            assert la.norm(a) == la.norm(a[::-1]) == 1 + 2 * odd * f.eps
            a[-1] = f.smallest_subnormal
            assert la.norm(a) == la.norm(a[::-1]) == 1 + (1 + odd) * f.eps
    block = np.broadcast_to(np.array([3., 4., np.inf, np.nan], dtype), (2**28, 4))
    np.testing.assert_equal(t.norm(block, axis=0), [3 * 2**14, 4 * 2**14, np.inf, np.nan])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("simd", ["auto", "avx2", "scalar"])
def test_paired_trigonometry(dtype, simd):
    rng = np.random.default_rng(61073)
    f = np.finfo(dtype)
    x = rng.uniform(-32, 32, 8199).astype(dtype)
    x[::19] = np.resize(np.array([0., -0., np.pi / 2, np.pi, np.inf, -np.inf, np.nan, 1e35,
                                   2**20, f.smallest_subnormal, -f.tiny, -f.max], dtype), x[::19].size)
    with core.execution(simd=simd):
        for a in (x[:0], x[:1], x[:7], x[:32], x[:63], x, x[::-2]):
            ref = el.sin(a), el.cos(a)
            out = np.empty_like(a), np.empty_like(a)
            for result in (el.sincos(a), el.sincos(a, out=out), t.evaluate(el.sincos(t.lazy(a)))):
                for got, expected in zip(result, ref):
                    same_bits(got, expected, dtype)
            live = a.copy()
            sine, cosine = el.sincos(live, out=(live, None))
            assert sine is live
            same_bits(live, ref[0], dtype)
            same_bits(cosine, ref[1], dtype)
        a = x.copy()
        s, c = el.sincos(a, out=(out := np.empty_like(a), a))
        assert c is a and s is out
        same_bits(a, el.cos(x), dtype)
        same_bits(out, el.sin(x), dtype)
        with pytest.raises(core.ShapeError):
            el.sincos(x, out=(x, x))
        z = t.lazy(x)
        c, s, original = t.evaluate((el.cos(z), el.sin(z), z))
        same_bits(original, x, dtype)
        same_bits(s, el.sin(x), dtype)
        same_bits(c, el.cos(x), dtype)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("n", [3, 67, 2053, 65539])
def test_signed_lines(dtype, n):
    rng = np.random.default_rng(921)
    x, y, z = rng.uniform(.01, 1, (3, n * 3)).astype(dtype)
    x[::19] = -0.
    x[1::113] = np.finfo(dtype).smallest_subnormal
    x[2::97] = 1.
    storage = np.full_like(x, -13.)
    with core.execution(threads=3, grain=227):
        for s, t, u in ((-1, 1, 1), (-1, -1, -1), (-1, 1, -1), (1, 1, -1),
                        (2, -3, 2), (-2, 3, -3), (3, 0, -1), (0, 0, -2)):
            def view(a, step):
                return a[::step][:n] if step else np.broadcast_to(a[1], (n,))

            a, b, c = view(x, s), view(y, t), view(z, -1)
            guard = np.ones(storage.size, bool)
            view(guard, u)[:] = False
            for op, args in ((el.sin, (a,)), (ar.add, (a,b)), (el.atan2, (a,b)),
                             (ar.fma, (a,b,c)), (ar.multiply_add, (b,a,c[:1]))):
                expected = op(*(v.copy() for v in args))
                same_bits(op(*args), expected, dtype)
                storage.fill(-13.)
                out = view(storage, u)
                assert op(*args, out=out) is out
                same_bits(out, expected, dtype)
                assert (storage[guard] == -13.).all()

            # Repeated calls may receive an exact alias with a signed step.
            out[:] = a
            expected = el.cos(a.copy())
            assert el.cos(out, out=out) is out
            same_bits(out, expected, dtype)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_line_alias_checks(dtype):
    buf = np.linspace(.01, .95, 1028, dtype=dtype)
    a, b = buf[::2], buf[1::2]
    original = a.copy()
    expected = el.exp(original)
    assert el.exp(a, out=b) is b
    same_bits(b, expected, dtype)
    same_bits(a, original, dtype)
    before = buf.copy()
    for source, dst in ((a[::-1], a), (a[1:], a[:-1]), (a[:1], a)):
        with pytest.raises(core.ShapeError):
            ar.add(source, dst, out=dst)
    invalid = np.lib.stride_tricks.as_strided(a, shape=a.shape, strides=(0,))
    with pytest.raises(core.ShapeError):
        el.sin(b, out=invalid)
    invalid.flags.writeable = False
    with pytest.raises(ValueError):
        el.sin(b, out=invalid)
    same_bits(buf, before, dtype)

    # The pointer may be aligned even though the stride or byte order is not.
    odd = np.ndarray((17,), dtype, np.zeros(17*16, np.uint8), strides=(np.dtype(dtype).itemsize + 1,))
    odd[:] = original[:17]
    for x in (odd, original.astype(np.dtype(dtype).newbyteorder("S"))[::-1]):
        same_bits(el.exp(x), el.exp(x.astype(dtype, order="C")), dtype)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("simd", ["auto", "avx2", "scalar"])
def test_in_place_repairs(dtype, simd):
    info = np.finfo(dtype)
    edges = np.array([0., -0., .5, -.25, -1., 1., info.smallest_subnormal,
                      3*info.smallest_subnormal, info.max, -info.max, np.inf, -np.inf,
                      np.nan, .625, 2., 5., -2., 8., 16., 19., 1e30, 1.25], dtype)
    tile = 2048 // np.dtype(dtype).itemsize
    with core.execution(simd=simd):
        for n in (tile - 1, tile, tile + 1, tile + 3, 3*tile + 7):
            x = np.resize(edges, n)
            y = np.resize(np.roll(edges, 6), n)
            for op in (el.sqrt, el.exp, el.log, el.tan, el.asin, el.cbrt, el.sinh, el.sinpi):
                a = x.copy()
                assert op(a, out=a) is a
                same_bits(a, op(x), dtype)
            for op in (el.hypot, el.pow, el.atan2):
                for left, right in ((x, y), (x, x), (x, y[:1]), (y[5:6], x)):
                    expected = op(left, right)
                    for index, item in enumerate((left, right)):
                        if item.size == 1:
                            continue
                        a = item.copy()
                        inputs = (a, a) if left is right else (left, a) if index else (a, right)
                        assert op(*inputs, out=a) is a
                        same_bits(a, expected, dtype)
            expected = el.sincos(x)
            for i in (0, 1):
                a = x.copy()
                out = (a, np.empty_like(a)) if i == 0 else (np.empty_like(a), a)
                actual = el.sincos(a, out=out)
                assert actual[i] is a
                for dst, ref in zip(actual, expected, strict=True):
                    same_bits(dst, ref, dtype)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("simd", ["auto", "avx2", "scalar"])
def test_interleaved_streams(dtype, simd):
    info = np.finfo(dtype)
    data = np.array([0., -0., np.inf, -np.inf, np.nan, info.max, -info.max, -1.,
                     info.smallest_subnormal, -info.smallest_subnormal, 1., .5, 2.], dtype)
    with core.execution(simd=simd, threads=3, grain=127):
        for n in [*range(15, 34), 517, 4099]:
            # Last active value is exactly the last address in each buffer.
            x = np.empty(2*n-1, dtype)
            y = np.empty_like(x)
            out = np.empty_like(x)
            a, b, z = x[::2], y[::2], out[::2]
            a[:] = np.resize(data,n)
            b[:] = np.resize(np.roll(data, 5), n)
            for op in (ar.add, ar.subtract, ar.multiply, ar.divide, ar.copysign, ar.abs, ar.negate, el.sqrt):
                unary = op in (ar.abs, ar.negate, el.sqrt)
                inputs = (a,) if unary else (a, b)
                ref = op(*(v.copy() for v in inputs))
                out.fill(-123.)
                assert op(*inputs, out=z) is z
                same_bits(z, ref, dtype)
                np.testing.assert_equal(out[1::2], -123.)
                z[:] = a
                assert op(z, *inputs[1:], out=z) is z
                same_bits(z, ref, dtype)
                np.testing.assert_equal(out[1::2], -123.)
                if not unary:
                    z[:] = b
                    assert op(a, z, out=z) is z
                    same_bits(z, ref, dtype)
                    np.testing.assert_equal(out[1::2], -123.)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("simd", ["auto", "avx2", "scalar"])
def test_parallel_blocks(dtype, simd):
    """Moving block boundaries must preserve broadcasts, aliases and tail lanes."""
    n = 32771
    rng = np.random.default_rng(20751)
    x, y = rng.uniform(-1., 1., (2, n)).astype(dtype)
    f = np.finfo(dtype)
    x[:10] = [0., -0., 1., -1., f.smallest_subnormal, -f.tiny, f.max, np.inf, -np.inf, np.nan]
    x[510:520] = x[-10:] = x[:10]
    shift = rng.integers(-170, 170, n, dtype=np.int32)
    for fn, args in ((el.exp, (x,)), (el.atan2, (x, y[:1])), (el.ldexp, (x, shift)),
                     (ar.fma, (x, y[:1], y)), (ar.where, (y > 0., x, y))):
        with core.execution(simd=simd, threads=1):
            expected = fn(*args)
        with core.execution(simd=simd, threads=7, grain=1024):
            a = x.copy()
            inputs = tuple(a if z is x else z for z in args)
            assert fn(*inputs, out=a) is a
            same_bits(a, expected, dtype)
    for fn, args in ((el.sincos, ()), (el.modf, ()), (el.frexp, ()), (ar.divmod, (y,))):
        with core.execution(simd=simd, threads=1):
            expected = fn(x, *args)
        with core.execution(simd=simd, threads=7, grain=1024):
            a = x.copy()
            first, second = fn(a, *args, out=(a, np.empty_like(expected[1])))
            assert first is a
            same_bits(first, expected[0], dtype)
            if second.dtype.kind == "i":
                np.testing.assert_array_equal(second, expected[1])
            else:
                same_bits(second, expected[1], dtype)
    with core.execution(simd=simd, threads=7, grain=1024):
        mask = ar.less(x, y[:1])
        assert ar.logical_or(mask, ar.isnan(x), out=mask) is mask
        np.testing.assert_array_equal(mask, (x < y[0]) | np.isnan(x))
