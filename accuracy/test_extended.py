"""Independent MPFR and MPC references for real and complex elementary functions."""
import math

import gmpy2 as g
import numpy as np
import pytest

from accuracy.check import REFERENCES, ulps
from accuracy.complex_inputs import (
    ROTATIONS, arithmetic_cases, increment_cases, inverse_cases, log_cases, polar_cases, power_cases,
    root_cases, rotation_cases, tangent_cases, wide_power_cases,
)
from accuracy.extended import complex_cases, real_cases, rounded_complex
from accuracy.real_inputs import reference as real_reference
from radix import arithmetic as ar, complex as cx, core, elementary as el, gpu, tensor


def execution_cases(single, double):
    for dtype in (single, double):
        yield pytest.param(dtype, "cpu", id=f"{dtype.__name__}-cpu")
        for device in gpu.devices():
            if dtype is single or device.fp64:
                yield pytest.param(dtype, device, id=f"{dtype.__name__}-{device.backend}{device.index}")


REAL_CASES = list(execution_cases(np.float32, np.float64))
COMPLEX_CASES = list(execution_cases(np.complex64, np.complex128))


def test_reference_inventory():
    # Changes to the public surface must be accompanied by a reference or an
    # explicit contract test for typed, conditional and multi-output functions.
    assert set(ar.__all__) - set(REFERENCES) - {"BigInt", "FixedPoint"} == set("""
        negate rint copysign nextafter fma floor_divide remainder ieee_remainder divmod
        minimum maximum fmin fmax clip isfinite isnan isinf signbit equal not_equal
        less less_equal greater greater_equal logical_and logical_or logical_xor logical_not where
    """.split())
    assert set(el.__all__) - set(REFERENCES) == set("""
        hypot cbrt sinh cosh tanh asinh acosh atanh sinpi cospi sincos frexp ldexp modf scalbn
    """.split())


@pytest.mark.parametrize("dtype,device", REAL_CASES)
def test_extended_mpfr(dtype, device):
    bits = np.finfo(dtype).bits
    failures = []
    for name, op, inputs, expected in real_cases(dtype, 1024):
        got = op(*inputs, device=device)
        worst = max(ulps(float(a), b, bits) for a, b in zip(got, expected))
        if worst:
            failures.append((name, worst))
    assert not failures, failures


@pytest.mark.parametrize("dtype,device", REAL_CASES)
def test_real_midpoint_plans(dtype, device):
    # Binary32 arguments whose results are close enough to halfway
    # to exercise a second evaluation. Keep both neighbors as well.
    words = np.array([
        0x364d79e0, 0x390d23e4, 0x33b8aa3b, 0x3dc252dd, 0x03b0ffa6, 0x3d8d6b23,
        0x3a1285ff, 0x3a0f1bbd, 0x3a71e7a2, 0x39e89768, 0x328885a3, 0x3c09d03d,
        0x41b5b653, 0x39b89ba2, 0x3d609528, 0x3ac37de2, 0x383a3ef1, 0x02974467,
        0x0197b60d, 0x3710001b,
    ], dtype="u4")
    info = np.finfo(dtype)
    t = np.concatenate([words.view("f4").astype(dtype),
                        np.array([0., .25, .5, 1., 2., info.eps, info.tiny, 1/3, np.pi/2], dtype)])
    with np.errstate(under="ignore"):
        t = np.concatenate([t, np.nextafter(t, dtype(0)), np.nextafter(t, dtype(8))])
    a = np.concatenate([t, -t])
    u = tensor.lazy(a if device == "cpu" else gpu.asarray(a, device=device))
    for group in ("sinpi cospi sin cos tan", "exp exp2 expm1 cbrt", "log log2 log10 log1p",
                  "sinh cosh tanh", "asin acos atan", "asinh acosh atanh"):
        names = group.split()
        plan = tensor.plan(tuple(getattr(el, name)(u) for name in names), device=device)
        for name, result in zip(names, plan(), strict=True):
            expected = real_reference(name, dtype, (a,))
            actual = result if device == "cpu" else result.numpy()
            np.testing.assert_array_equal(actual, expected, err_msg=name)
            np.testing.assert_array_equal(np.signbit(actual[expected == 0]),
                                          np.signbit(expected[expected == 0]), err_msg=name)

    low = np.nextafter(info.eps, dtype(0))
    high = np.nextafter(info.eps, dtype(1))
    x = np.array([low, low, high, 1/3, np.nextafter(dtype(1/3), dtype(0)), -low], dtype)
    y = np.array([-3, 1.5, 1.5, -1, -1, -3], dtype)
    np.testing.assert_array_equal(el.pow(x, y, device=device), real_reference("pow", dtype, (x, y)))


@pytest.mark.parametrize("device", [pytest.param(d, id=f"{d.backend}{d.index}") for d in gpu.devices()])
def test_device_cosine_divergence(device):
    # Adjacent lanes take different branches of the final rounding
    # check. The rare three-word call must preserve the other lanes.
    centers = np.array([0x4699c280, 0x49615c80, 0x4a599d00, 0x4adfc180], np.uint32)
    x = (centers[:, None] + np.arange(256, dtype=np.uint32)).ravel().view(np.float32)
    expected = real_reference("cos", np.float32, (x,))
    block = np.tile(x, 128)
    for _ in range(3):
        actual = el.cos(block, device=device)
        np.testing.assert_array_equal(actual, np.tile(expected, 128))


@pytest.mark.parametrize("dtype,device", REAL_CASES)
def test_fractional_power_ties(dtype, device):
    # (j^d)^(n/d) is an odd integer with one more bit than the
    # significand. Also scale exact powers to half a subnormal step.
    if dtype is np.float32:
        rows = [(j, 2, 3, 0) for j in range(257, 321, 2)]
        rows += [(j, 4, 5, 0) for j in (29, 31)]
        rows += [(j, 2, 3, -50) for j in (3, 5, 7, 261, 269)]
    else:
        rows = [(j, 2, 3, 0) for j in range(208065, 208193, 2)]
        rows += [(5, 16, 23, 0), (7, 16, 19, 0), (63, 8, 9, 0)]
        rows += [(j, 4, 5, -215) for j in (3, 5, 7, 9)]
    x = np.array([math.ldexp(j**d, k*d) for j, d, _, k in rows], dtype)
    y = np.array([n/d for _, d, n, _ in rows], dtype)
    x = np.concatenate([x, np.nextafter(x, dtype(0)), np.nextafter(x, dtype(np.inf))])
    y = np.tile(y, 3)
    expected = real_reference("pow", dtype, (x, y))
    np.testing.assert_array_equal(el.pow(x, y, device=device), expected)
    expr = el.pow(tensor.lazy(x), tensor.lazy(y))
    np.testing.assert_array_equal(tensor.plan(expr, device=device)(), expected)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("name", ["sinh", "cosh", "tanh", "asinh", "acosh", "atanh"])
def test_hyperbolic_rounding(dtype, name):
    info = np.finfo(dtype)
    rng = np.random.default_rng(8214 + info.bits)
    fn, reference = getattr(el, name), getattr(g, name)
    inverse = getattr(g, name[1:] if name.startswith("a") else "a"+name)
    powers = np.ldexp(dtype(1), np.arange(info.minexp - info.nmant, info.maxexp))
    edges = [0., -0., .125, .5, 1., 2., 20., 40., 90., 680., info.max, np.inf, np.nan,
             np.log(float(info.max)) + math.log(2)]
    # Map adjacent output midpoints back to the input grid. Include
    # neighbors on either side, both signs and the entire exponent range.
    outputs = {"sinh": (0., 20.), "cosh": (1., 20.), "tanh": (0., 1.),
               "asinh": (0., 8.), "acosh": (0., 8.), "atanh": (0., 4.)}
    targets = rng.uniform(*outputs[name], 1024).astype(dtype)
    with g.context(precision=192):
        hard = [float(inverse((g.mpfr(float(a)) + g.mpfr(float(b)))/2))
                for a, b in zip(targets, np.nextafter(targets, dtype(np.inf)))]
    with np.errstate(over="ignore", under="ignore"):
        centers = np.concatenate((powers, np.array(edges+hard, dtype)))
        x = np.concatenate((centers, np.nextafter(centers, dtype(0)),
                            np.nextafter(centers, dtype(np.inf)), rng.uniform(0, 1, 2048).astype(dtype),
                            rng.uniform(1, 711, 2048).astype(dtype)))
    x = np.concatenate((x, -x))
    rng.shuffle(x)
    cells = np.arange(-512, 513, dtype=dtype) / dtype(64)
    if name in ("asinh", "acosh", "atanh"):
        # Include all changes of centre on the inverse function grids.
        if name == "atanh":
            edges = [1 - (1-j/128)*2.**-k for k in range(7) for j in range(65)]
        else:
            shift = int(name == "acosh")
            edges = [(1+j/64)*2.**k + (1 if shift else -1)
                     for k in range(-4*shift, 4) for j in range(65)]
        extra = np.asarray(edges, dtype=dtype)
        cells = np.concatenate((cells, extra, -extra))
    x = np.concatenate((cells, np.nextafter(cells, dtype(-np.inf)),
                        np.nextafter(cells, dtype(np.inf)), x))
    with g.ieee(info.bits):
        expected = np.asarray([float(reference(g.mpfr(float(v)))) for v in x], dtype=dtype)
    bits = np.uint32 if dtype is np.float32 else np.uint64
    keep = ~np.isnan(expected)
    for simd in ("auto", "scalar"):
        with core.execution(simd=simd):
            actual = fn(x)
        np.testing.assert_array_equal(np.isnan(actual), ~keep, err_msg=simd)
        np.testing.assert_array_equal(actual[keep].view(bits), expected[keep].view(bits), err_msg=simd)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_floor_quotient_exact_integer(dtype):
    info = np.finfo(dtype)
    rng = np.random.default_rng(199)
    n = 65536
    ex = rng.integers(info.minexp, info.maxexp, n)
    # Focus on quotients that use every significand bit, then cross
    # into the range where not every integer has a representation.
    ey = ex - rng.integers(info.nmant - 4, info.nmant + 11, n)
    ey[::3] = rng.integers(info.minexp - info.nmant, info.maxexp, ey[::3].size)
    with np.errstate(under="ignore"):
        x = np.ldexp(rng.uniform(-1, 1, n).astype(dtype), ex)
        y = np.ldexp(rng.uniform(-1, 1, n).astype(dtype), ey)
    if dtype == np.float32:
        x[:2] = [float.fromhex("0x1.83a5bcp+85"), float.fromhex("0x1.1c18cap+93")]
        y[:2] = [float.fromhex("0x1.aca132p+62"), float.fromhex("0x1.83609ap+70")]
    keep = (x != 0) & (y != 0)
    x, y = x[keep], y[keep]
    # Exact rational integer division, then a single IEEE conversion.
    with g.ieee(info.bits):
        ref = np.array([float(g.mpfr(g.mpq(float(a)) // g.mpq(float(b))))
                        for a, b in zip(x, y)], dtype=dtype)
    for simd in ("auto", "scalar"):
        with core.execution(simd=simd):
            np.testing.assert_array_equal(ar.floor_divide(x, y), ref)
            q, r = ar.divmod(x, y)
            np.testing.assert_array_equal(q, ref)
            np.testing.assert_array_equal(r, ar.remainder(x, y))
    for device in gpu.devices():
        if dtype is np.float32 or device.fp64:
            np.testing.assert_array_equal(ar.floor_divide(x, y, device=device), ref,
                                          err_msg=str(device))


@pytest.mark.parametrize("dtype,device", REAL_CASES)
def test_binary_decomposition_and_scaling(dtype, device):
    info = np.finfo(dtype)
    rng = np.random.default_rng(8880)
    bits = np.uint32 if dtype is np.float32 else np.uint64
    exponents = np.arange(info.minexp - info.nmant, info.maxexp, dtype=np.int32)
    powers = np.ldexp(np.ones_like(exponents, dtype=dtype), exponents)
    raw = rng.integers(0, np.iinfo(bits).max, 32768, dtype=bits).view(dtype)
    x = np.concatenate((powers, -powers, np.nextafter(powers, dtype(0)),
                        raw[np.isfinite(raw)], np.array([0., -0., np.inf, -np.inf], dtype)))
    m, e = el.frexp(x, device=device)
    rm, re = np.frexp(x)
    re[~np.isfinite(x)] = 0
    np.testing.assert_array_equal(m.view(bits), rm.view(bits))
    np.testing.assert_array_equal(e, re)
    np.testing.assert_array_equal(el.ldexp(m, e, device=device).view(bits), x.view(bits))
    k = rng.integers(-2 * info.maxexp, 2 * info.maxexp, x.size, dtype=np.int32)
    # Include many halfway cases when the result lands on the subnormal grid.
    k[::2] = info.minexp - re[::2] + rng.integers(-info.nmant, 2, re[::2].size)
    with np.errstate(over="ignore", under="ignore"):
        ref = np.ldexp(x, k)
    np.testing.assert_array_equal(el.ldexp(x, k, device=device).view(bits), ref.view(bits))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_half_turns_full_range(dtype):
    info = np.finfo(dtype)
    rng = np.random.default_rng(1716)
    e = np.arange(info.minexp - info.nmant, info.maxexp)
    small = np.arange(-128, 129, dtype=dtype) / dtype(4)
    powers = np.ldexp(np.ones_like(e, dtype=dtype), e)
    grid = np.concatenate((small, powers, -powers, np.array([-0., info.max, -info.max], dtype)))
    with np.errstate(over="ignore", under="ignore"):
        x = np.concatenate((grid, np.nextafter(grid, dtype(0)),
                            np.nextafter(grid, np.copysign(dtype(np.inf), grid)),
                            rng.uniform(-1e3, 1e3, 4096).astype(dtype)))
    x = x[np.isfinite(x)]
    with g.context(precision=256):
        pi = g.const_pi()
        turns = [g.remainder(g.mpfr(float(v)), 2) for v in x]
        sine = [g.sin(v * pi) if v not in (0, 1, -1) else math.copysign(0., a)
                for v, a in zip(turns, x)]
        cosine = [g.cos(v * pi) if abs(v) != .5 else 0. for v in turns]
    for fn, values in ((el.sinpi, sine), (el.cospi, cosine)):
        with g.ieee(info.bits):
            expected = np.array([float(+v) for v in values], dtype=dtype)
        for simd in ("auto", "avx2", "scalar"):
            with core.execution(simd=simd):
                y = fn(x)
                np.testing.assert_array_equal(y, expected)
                np.testing.assert_array_equal(np.signbit(y), np.signbit(expected))
                np.testing.assert_array_equal(fn(x[::-1]), expected[::-1])
                assert np.isnan(fn(np.array([np.inf, -np.inf, np.nan, np.inf], dtype))).all()


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_cube_root_midpoints_and_exponents(dtype):
    info = np.finfo(dtype)
    rng = np.random.default_rng(6305)
    e = np.arange(info.minexp - info.nmant, info.maxexp)
    # Cover every exponent, either side of each cell boundary, and the
    # inputs nearest to the cubes of target-format midpoints.
    powers = np.ldexp(np.ones_like(e, dtype=dtype), e)
    centers = np.arange(16, 33, dtype=dtype) / dtype(16)
    grid = np.concatenate([np.ldexp(centers, j) for j in range(3)])
    with g.context(precision=256):
        v = rng.uniform(1, 2, 4096).astype(dtype)
        cubes = [(g.mpfr(float(x)) + g.mpfr(float(info.eps)) / 2)**3 for x in v]
    with g.ieee(info.bits):
        near = np.array([float(+x) for x in cubes], dtype=dtype)
    positive = np.concatenate((powers, grid, near, [dtype(0), dtype(info.max), dtype(np.inf), dtype(np.nan)]))
    with np.errstate(over="ignore", under="ignore"):
        x = np.concatenate((positive, -positive,
                            np.nextafter(positive, dtype(0)), np.nextafter(positive, dtype(np.inf))))
    with g.ieee(info.bits):
        ref = np.array([float(g.cbrt(g.mpfr(float(a)))) for a in x], dtype=dtype)
    for simd in ("auto", "avx2", "scalar"):
        with core.execution(simd=simd):
            output = el.cbrt(x)
            np.testing.assert_array_equal(output, ref)
            scalar = np.fromiter(map(el.cbrt, x), dtype, x.size)
            np.testing.assert_array_equal(scalar, ref)
            np.testing.assert_array_equal(np.signbit(scalar[~np.isnan(x)]), np.signbit(x[~np.isnan(x)]))
            np.testing.assert_array_equal(np.signbit(output[~np.isnan(x)]), np.signbit(x[~np.isnan(x)]))
            np.testing.assert_array_equal(el.cbrt(x[::-1]), ref[::-1])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_hypot_full_range(dtype):
    info = np.finfo(dtype)
    rng = np.random.default_rng(6742)
    # Pair comparable magnitudes as well as unrelated exponents, including
    # the full subnormal grid. MPFR's hypot rounds in the target context.
    e = rng.integers(info.minexp - info.nmant, info.maxexp, 4096)
    with np.errstate(under="ignore"):
        a = np.ldexp(rng.uniform(-1, 1, e.size).astype(dtype), e)
        b = np.ldexp(rng.uniform(-1, 1, e.size).astype(dtype), e)
    b[::3] = np.roll(b[::3], 1)
    special = [info.max, -info.max, info.smallest_subnormal, info.tiny, -0., 0.,
               np.inf, -np.inf, np.nan, 1., 2.**-27, 3., 4.]
    x, y = np.meshgrid(np.array(special, dtype), np.array(special, dtype))
    # A result at a power of two has different upper and lower gaps.
    # Straddle both midpoints after squaring, at every normal exponent.
    powers = np.ldexp(dtype(1), np.arange(info.minexp, info.maxexp))
    with np.errstate(under="ignore", over="ignore"):
        predecessor = np.nextafter(powers, dtype(0))
        z = np.concatenate((powers, predecessor))
        other = np.concatenate((powers, powers*dtype(np.sqrt(.5))))
        other *= dtype(np.sqrt(info.eps))
        a = np.concatenate((a, x.ravel(), z, z, z))
        b = np.concatenate((b, y.ravel(), other, np.nextafter(other, dtype(0)),
                            np.nextafter(other, dtype(np.inf))))
        if dtype is np.float32:
            # Two double-rounding counterexamples and two exact ties.
            # Scale to every exponent and swap the operand order.
            legs = np.array([
                (float.fromhex("0x1.0000e4p0"), float.fromhex("0x1.6a0a88p-12")),
                (float.fromhex("0x1.000106p0"), float.fromhex("0x1.6a0aap-12")),
                (16777215 / 2**24, 8192 / 2**24),
                (5823909 / 2**24, 18444288 / 2**24),
            ], dtype)
        else:
            # m^2 - n^2 and 2mn are exact. The odd hypotenuses are
            # congruent to 1 and 3 modulo 4, respectively.
            legs = np.array([(k * (m*m - n*n), k * 2*m*n) for k, m, n in (
                (1, 2**26 + 2, 2**26 - 1), (3, 3 * 2**24, 2**25 + 1)
            )], dtype) / 2.**53
        u, v = (legs.T[:, :, None] * powers).reshape(2, -1)
        a = np.concatenate((a, u, -v))
        b = np.concatenate((b, -v, u))
    with g.ieee(info.bits):
        expected = np.array([float(g.hypot(g.mpfr(float(i)), g.mpfr(float(j))))
                             for i, j in zip(a, b)], dtype)
    for simd in ("auto", "avx2", "scalar"):
        with core.execution(simd=simd):
            output = el.hypot(a, b)
            np.testing.assert_array_equal(output, expected)
            legs = np.stack((a, b), axis=-1)
            for stride in (1, -1):
                norms = tensor.norm(legs[:, ::stride], axis=1)
                np.testing.assert_array_equal(norms, expected)
                assert not np.signbit(norms[norms == 0]).any()
            assert not np.signbit(output[output == 0]).any()
            work = b.copy()
            assert el.hypot(a, work, out=work) is work
            np.testing.assert_array_equal(work, expected)


@pytest.mark.parametrize("dtype,device", COMPLEX_CASES)
def test_complex_mpc(dtype, device):
    eps = np.finfo(dtype).eps
    for name, op, inputs, expected in complex_cases(dtype, 128):
        np.testing.assert_allclose(op(*inputs, device=device), expected, rtol=16*eps, atol=4*eps, err_msg=name)


@pytest.mark.parametrize("name", ["exp", "exp2", "expm1", "sin", "cos", "sinh", "cosh"])
def test_complex_final_rounding(name):
    # The factors in a component must keep their low words until after
    # multiplication. A norm-based tolerance misses errors close to an axis.
    rng = np.random.default_rng(5421)
    values = rng.uniform(-8, 8, (2051, 2)).view(np.complex128).ravel()
    angles = np.pi/2 * np.arange(-32, 33)
    near = np.concatenate((angles, np.nextafter(angles, -np.inf), np.nextafter(angles, np.inf)))
    edges = [complex(x, y) for x in (-710., -1., .25, 1., 8., 41., 680., 710., 1024.)
             for y in (1., -1.25, 1e-80, np.finfo(float).smallest_subnormal)]
    if name in ("sin", "cos"):
        edges = [complex(z.imag, z.real) for z in edges]
    z = np.concatenate((values, near + .375j, .25 + 1j*near, edges))
    rng.shuffle(z)
    with g.context(precision=384):
        log_two = g.log(2)
        reference = {"exp2": lambda v: g.exp(v*log_two), "expm1": lambda v: g.exp(v)-1}.get(name)
        reference = reference or getattr(g, name)
        expected = np.array([complex(reference(g.mpc(complex(v)))) for v in z])
    fn = getattr(cx, name)
    for simd in ("auto", "scalar"):
        with core.execution(simd=simd):
            out = z.copy()
            assert fn(out, out=out) is out
            np.testing.assert_array_equal(out.view("f8"), expected.view("f8"), err_msg=simd)
    if name in ("sin", "cos"):
        left, right = z.copy(), np.empty_like(z)
        cx.sincos(left, out=(left, right))
        np.testing.assert_array_equal((left if name == "sin" else right).view("f8"), expected.view("f8"))


def check_complex_components(name, inputs, expected, device):
    args = inputs if isinstance(inputs, tuple) else (inputs,)
    op = getattr(cx, name)
    word = "u4" if expected.dtype == np.complex64 else "u8"

    def check(actual, path):
        assert actual.shape == expected.shape and actual.dtype == expected.dtype
        bits = np.ascontiguousarray(actual).view(word)
        np.testing.assert_array_equal(bits, expected.view(word), err_msg=f"{name} {path}")

    if device != "cpu":
        check(op(*args, device=device), device)
        resident = [tensor.lazy(gpu.asarray(a, device=device)) for a in args]
        graph = tensor.plan(op(*resident), device=device)
        check(graph().numpy(), "resident")
        return

    for simd in ("auto", "scalar"):
        with core.execution(simd=simd):
            for i in range(len(args)):
                inputs = list(args)
                inputs[i] = out = args[i].copy()
                assert op(*inputs, out=out) is out
                check(out, simd)
            graph = tensor.plan(op(*(tensor.lazy(a) for a in args)), device="cpu")
            check(graph(), simd)
            check(op(*(a[::-1] for a in args))[::-1], simd)
            if len(args) == 2:
                z, w = args
                for pair in ((z[:1], w), (z, w[:1])):
                    broadcast = op(*pair)
                    dense = op(*(np.ascontiguousarray(x) for x in np.broadcast_arrays(*pair)))
                    np.testing.assert_array_equal(broadcast.view(word), dense.view(word))


@pytest.mark.parametrize("dtype,device", COMPLEX_CASES)
@pytest.mark.parametrize("name", ROTATIONS)
def test_complex_rotation_rounding(name, dtype, device):
    z, expected = rotation_cases(name, dtype, 129)
    check_complex_components(name, z, expected, device)
    if device == "cpu" and name in ("sin", "cos"):
        for simd in ("auto", "scalar"):
            with core.execution(simd=simd):
                for alias in (0, 1):
                    src = z.copy()
                    out = [np.empty_like(src), np.empty_like(src)]
                    out[alias] = src
                    cx.sincos(src, out=tuple(out))
                    result = out[0 if name == "sin" else 1]
                    word = "u4" if z.dtype == np.complex64 else "u8"
                    np.testing.assert_array_equal(result.view(word), expected.view(word))


@pytest.mark.parametrize("dtype,device", COMPLEX_CASES)
def test_complex_sqrt_rounding(dtype, device):
    z, ref = root_cases(dtype, 2051)
    check_complex_components("sqrt", z, ref, device)


@pytest.mark.parametrize("dtype,device", COMPLEX_CASES)
@pytest.mark.parametrize("cases", [power_cases, wide_power_cases])
def test_complex_power_rounding(dtype, device, cases):
    check_complex_components("pow", *cases(dtype, 2051), device)


@pytest.mark.parametrize("dtype,device", COMPLEX_CASES)
def test_complex_limits(dtype, device):
    # One component may stay determinate at infinity. Compare both
    # coordinates separately so a NaN cannot mask the other value.
    inf, nan = np.inf, np.nan
    cases = (
        ("exp", [complex(-inf, -inf), complex(inf, nan)], None,
         [complex(0., -0.), complex(inf, nan)]),
        ("sin", [complex(-0., inf), complex(inf, -0.)], None,
         [complex(-0., inf), complex(nan, -0.)]),
        ("cosh", [complex(inf, -0.), complex(-inf, -0.)], None,
         [complex(inf, -0.), complex(inf, 0.)]),
        ("atan", [complex(inf, nan), complex(-inf, nan)], None,
         [complex(np.pi/2, 0.), complex(-np.pi/2, 0.)]),
        ("acos", [complex(inf, nan), complex(0., nan)], None,
         [complex(nan, -inf), complex(np.pi/2, nan)]),
        ("multiply", [complex(inf, nan), complex(0., -inf)], [1.+1j, 1.+0j],
         [complex(inf, inf), complex(nan, -inf)]),
        ("divide", [complex(inf, nan), 1.-2j, -2.+1j], [1.+1j, complex(-inf, 0.), 0j],
         [complex(inf, -inf), complex(-0., 0.), complex(-inf, inf)]),
        ("pow", [0., 0., 0., 0., 2., -1., complex(inf, 0.)],
         [0., -1., 1j, 1.+2j, inf, complex(0., inf), -1.],
         [1., complex(inf, nan), complex(nan, nan), 0., complex(inf, nan), 0., 0.]),
    )
    for name, left, right, expected in cases:
        args = [np.asarray(left, dtype)]
        if right is not None:
            args.append(np.asarray(right, dtype))
        result = getattr(cx, name)(*args, device=device)
        ref = np.asarray(expected, dtype).view(result.real.dtype)
        actual = result.view(result.real.dtype)
        np.testing.assert_array_equal(actual, ref, err_msg=name)
        np.testing.assert_array_equal(np.signbit(actual[ref == 0]), np.signbit(ref[ref == 0]), err_msg=name)


@pytest.mark.parametrize("dtype,device", COMPLEX_CASES)
def test_complex_polar_rounding(dtype, device):
    for name, args, ref in polar_cases(dtype, 257):
        fn = getattr(el if name in ("atan2", "hypot") else cx, name)
        direct = fn(*args, device=device)
        plan = tensor.plan(fn(*(tensor.lazy(a) for a in args)), device=device)
        outputs = [direct, plan()]
        if device != "cpu":
            resident = [tensor.lazy(gpu.asarray(a, device=device)) for a in args]
            outputs.append(tensor.plan(fn(*resident), device=device)().numpy())
        for actual in outputs:
            assert actual.shape == ref.shape and actual.dtype == ref.dtype
            np.testing.assert_array_equal(actual, ref, err_msg=name)
            np.testing.assert_array_equal(np.signbit(actual[ref == 0]), np.signbit(ref[ref == 0]))


@pytest.mark.parametrize("dtype,device", COMPLEX_CASES)
def test_argument_and_radius_midpoints(dtype, device):
    # Neighbors of rounding boundaries from independent angle and
    # log-radius sweeps, plus the unit-circle cancellation at 1-eps.
    pairs = np.array([
        [0x3eae2025, 0x3f8b9da5], [0x3d0b075f, 0x3c6659b8],
        [0x3f1c5fce, 0x3e818b6e], [0x3e9ebf46, 0x4088aba2],
        [0x3f2f5406, 0x3f5f38d9], [0x3f6f024b, 0xb6bbf863],
        [0x3f0b075f, 0x3e6659b8], [0xbf0f9324, 0xbf87905c],
        [0x9d12230a, 0x2e89ed00], [0xbf476928, 0xbea53283],
        [0x03b39fa6, 0xb00d5800], [0x90aa5c08, 0x2841c400],
    ], dtype="u4")
    info = np.finfo(dtype)
    delta = info.eps**1.5
    near = [complex(x, y*delta) for x in (1-info.eps, info.eps-1)
            for y in (.25, -.5, .8, -.82, 1.)]
    # For this mantissa x*(1/x) rounds down. The first table
    # boundary can still round up to cell 1 in the angle reduction.
    x = float.fromhex("0x1.a4e71a2eae7b0p+0")
    for j in (1, 3, 127, 255):
        y = x*j/256
        near.extend(complex(x, b) for b in (math.nextafter(y, 0.), y, math.nextafter(y, 2.)))
    z = np.concatenate([pairs.view("c8").ravel().astype(dtype), np.array(near, dtype)])
    z = np.concatenate([z, z.conj(), 1j*z])
    y, x = np.ascontiguousarray(z.imag), np.ascontiguousarray(z.real)
    with g.ieee(info.bits):
        arg = np.array([float(g.atan2(g.mpfr(float(b)), g.mpfr(float(a))))
                        for b, a in zip(y, x, strict=True)], dtype=x.dtype)
    np.testing.assert_array_equal(el.atan2(y, x, device=device), arg)
    np.testing.assert_array_equal(cx.angle(z, device=device), arg)
    with g.context(precision=640):
        for name in ("log", "log1p", "log2", "log10"):
            scale = g.log(2) if name == "log2" else g.log(10) if name == "log10" else 1
            values = [g.log(g.mpc(complex(a)) + int(name == "log1p")) / scale for a in z]
            check_complex_components(name, z, rounded_complex(values, dtype), device)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_complex_polar_cells(dtype):
    # Cover the shift between log1p and log, several mantissa cells,
    # and the first and last reduced-angle cells on either side of 1.
    f = np.finfo(dtype).dtype.type
    cells = np.array([1, 3, 4, 5, 127, 128, 511, 1023], dtype=f)
    y = f(.5)
    x = np.sqrt(4*y/(cells / 1024) - (y-1)**2)
    ratios = np.array([1, 2, 63, 64, 126, 127, 128, 129], dtype=f) / 128
    a = np.sqrt((1 + cells / 1024) / (1 + ratios**2))

    def neighbors(v):
        return np.stack([np.nextafter(v, f(0)), v, np.nextafter(v, f(np.inf))])

    points = np.concatenate([(neighbors(x) + 1j*y).ravel(),
                             (a + 1j*neighbors(a*ratios)).ravel(),
                             (neighbors(a) + 1j*a*ratios).ravel()]).astype(dtype)
    z = np.concatenate([points, -points, points.conj(), 1j*points])
    with g.context(precision=384):
        inputs = [g.mpc(complex(a)) for a in z]
        for name in ("atan", "atanh", "asin", "acos", "log", "log1p", "log2", "log10"):
            if name.startswith("log"):
                scale = g.log(2) if name == "log2" else g.log(10) if name == "log10" else 1
                values = [g.log(a + int(name == "log1p")) / scale for a in inputs]
            else:
                values = [getattr(g, name)(a) for a in inputs]
            expected = rounded_complex(values, dtype)
            check_complex_components(name, z, expected, "cpu")
            op = getattr(cx, name)
            scalar = np.array([op(a) for a in z], dtype=dtype)
            word = "u4" if f is np.float32 else "u8"
            np.testing.assert_array_equal(scalar.view(word), expected.view(word), err_msg=name)


@pytest.mark.parametrize("dtype,device", COMPLEX_CASES)
def test_complex_inverse_midpoints(dtype, device):
    # With cosh(v)-1 near 2^-25 the low word matters before sqrt.
    points = np.array([
        -0.0002722993451359406+0.000400280219284751j,
        -4.8089170893773744e-45+0.00040062384794379625j,
        -0.00031002279706769784-0.0007227931627970339j,
        0.00046744921180375833+4.644972193133816e-10j,
        -0.00027496063280691845+0.02345040011628452j,
        -1-7.721059902543459e-11j, 1.790771722793579+1.157302975654602j,
        -0.9366646409034729-0.3879791796207428j,
    ], dtype)
    f = np.finfo(dtype).dtype.type
    boundary = f(2.**-12)
    y = np.array([np.nextafter(boundary, f(0)), boundary, np.nextafter(boundary, f(1))])
    x = np.linspace(-.999, .999, 237).astype(f)
    z = np.concatenate([points, (x[:, None] + 1j*y).ravel()])
    z = np.concatenate([z, -z, z.conj(), z*1j])
    with g.context(precision=384):
        for name in ("asin", "acos", "asinh", "acosh", "atan", "atanh"):
            fn = getattr(g, name)
            ref = rounded_complex([fn(g.mpc(complex(a))) for a in z], dtype)
            check_complex_components(name, z, ref, device)


@pytest.mark.parametrize("dtype,device", COMPLEX_CASES)
def test_complex_rotation_midpoints(dtype, device):
    points = np.array([
        [0xc18f3829, 0xc09c6b39], [0x4102005a, 0xc10b9315], [0x3f800000, 0x2114e954],
        [0x98db6787, 0xc2474119], [0xbe421bff, 0x3f1da04a], [0x3e13135c, 0x3f03d12d],
        [0x2c4eb6ec, 0x42d88ecb], [0x42d88ecb, 0x2c4eb6ec],
    ], dtype="u4").view("c8").ravel().astype(dtype)
    periods = np.array([
        [0x33da9596, 0xc34f5876], [0x34f45f61, 0x41fb5354], [0xa1dfc261, 0xc38a3aee],
        [0x3438ea25, 0xcea5e1b6], [0x87568174, 0x43cf5845], [0x8003d88c, 0xf4aa842a],
    ], dtype="u4").view("c8").ravel().astype(dtype)
    with g.context(precision=640):
        for name in ("exp", "exp2", "expm1", "sin", "cos", "sinh", "cosh", "tan", "tanh"):
            z = np.concatenate([points, periods]) if name.startswith("exp") else points
            z = np.concatenate([z, -z, z.conj()])
            args = [g.mpc(complex(t)) for t in z]
            if name == "exp2":
                values = [g.exp(a*g.log(2)) for a in args]
            elif name == "expm1":
                values = [g.exp(a)-1 for a in args]
            else:
                values = [getattr(g, name)(a) for a in args]
            check_complex_components(name, z, rounded_complex(values, dtype), device)


@pytest.mark.parametrize("dtype,device", COMPLEX_CASES)
def test_complex_tangent_saturation(dtype, device):
    # At these magnitudes the correction to one and the small component
    # both underflow. The latter retains the sign of sin(2*angle).
    cases = [(a, b) for a in (1e20, np.finfo(dtype).max)
             for b in (0.25, 2., -0.25, -2.)]
    for name in ("tan", "tanh"):
        args, expected = [], []
        for magnitude, angle in cases:
            zero = math.copysign(0., math.sin(2*angle))
            for sign in (1, -1):
                x = sign * float(magnitude)
                if name == "tan":
                    args.append(complex(angle, x))
                    expected.append(complex(zero, sign))
                else:
                    args.append(complex(x, angle))
                    expected.append(complex(sign, zero))
        check_complex_components(name, np.array(args, dtype), np.array(expected, dtype), device)


@pytest.mark.parametrize("dtype,device", COMPLEX_CASES)
def test_complex_product_residuals(dtype, device):
    # Dyadic multipliers create exact midpoints. In each following
    # block the rounded products straddle a binade or nearly cancel.
    real = np.finfo(dtype).dtype.type
    rng = np.random.default_rng(49103)
    x = rng.uniform(1., 2., (263, 2)).astype(real).view(dtype).ravel()
    y = np.full_like(x, -1.125+.3125j)
    a, b = x.real, x.imag
    z = np.empty_like(x)
    z.real = 1/a
    z.imag = np.nextafter(1/b, real(0))
    scales = (-901, -900, -899, 0, 512) if dtype == np.complex128 else (-127, -126, -125, 0, 64)
    powers = np.ldexp(np.ones(len(x), dtype=real), np.resize(scales, len(x)))
    weights = np.empty_like(x)
    weights.real, weights.imag = b, np.nextafter(a, real(2))
    left = np.r_[x, x, x, x]
    right = np.r_[y, z*powers, weights*powers, np.conj(x)]
    with g.context(precision=320):
        expected = rounded_complex((g.mpc(complex(u))*g.mpc(complex(v))
                                    for u, v in zip(left, right, strict=True)), dtype)
    check_complex_components("multiply", (left, right), expected, device)
    word = "u8" if dtype == np.complex128 else "u4"
    for args in ((x, y[:1]), (y[:1], x)):
        actual = cx.multiply(*args, device=device)
        np.testing.assert_array_equal(actual.view(word), expected[:len(x)].view(word))


@pytest.mark.parametrize("dtype,device", COMPLEX_CASES)
def test_complex_arithmetic_rounding(dtype, device):
    for name, args, ref in arithmetic_cases(dtype, 2051):
        check_complex_components(name, args, ref, device)


@pytest.mark.parametrize("name", ["asin", "acos", "atan", "asinh", "acosh", "atanh"])
@pytest.mark.parametrize("dtype,device", COMPLEX_CASES)
def test_complex_inverse_rounding(name, dtype, device):
    z, ref = inverse_cases(name, dtype, 1027)
    check_complex_components(name, z, ref, device)


@pytest.mark.parametrize("name", ["tan", "tanh"])
@pytest.mark.parametrize("dtype,device", COMPLEX_CASES)
def test_complex_tangent_rounding(name, dtype, device):
    check_complex_components(name, *tangent_cases(name, dtype, 2049), device)


@pytest.mark.parametrize("name", ["log", "log1p", "log2", "log10"])
@pytest.mark.parametrize("dtype,device", COMPLEX_CASES)
def test_complex_log_rounding(name, dtype, device):
    check_complex_components(name, *log_cases(name, dtype, 1027), device)


@pytest.mark.parametrize("dtype,device", COMPLEX_CASES)
def test_complex_increment_rounding(dtype, device):
    check_complex_components("expm1", *increment_cases(dtype, 127), device)


def test_complex_expm1_cancellation():
    # Place x on both sides of exp(x)*cos(y) = 1. The real component
    # can lose over 100 bits to cancellation.
    y = np.geomspace(2.**-60, .5, 127)
    with g.context(precision=384):
        x = np.array([float(-g.log(g.cos(g.mpfr(float(t))))) for t in y])
        z = np.concatenate([v + 1j*y for v in (np.nextafter(x, 0.), x, np.nextafter(x, np.inf))])
        ref = np.array([complex(g.exp(g.mpc(complex(v)))-1) for v in z])
    for simd in ("auto", "scalar"):
        with core.execution(simd=simd):
            np.testing.assert_array_equal(cx.expm1(z).view("f8"), ref.view("f8"))
    axis = np.array([complex(x, y) for x in (1., -1., .25, -0.) for y in (0., -0.)])
    result = cx.expm1(axis)
    np.testing.assert_array_equal(result.real.view("u8"), el.expm1(axis.real).view("u8"))
    np.testing.assert_array_equal(result.imag.view("u8"), axis.imag.view("u8"))


def test_complex_single_expm1_cancellation():
    y = np.exp2(-np.arange(2, 73, dtype=np.float32))
    x = .5*y*y
    z = np.concatenate([v + 1j*y for v in (np.nextafter(x, np.float32(0)), x,
                                             np.nextafter(x, np.float32(1)))])
    with g.context(precision=512):
        ref = np.array([complex(g.exp(g.mpc(complex(v)))-1) for v in z], np.complex64)
    assert z.dtype == np.complex64
    for simd in ("auto", "scalar"):
        with core.execution(simd=simd):
            out = z.copy()
            cx.expm1(out, out=out)
            np.testing.assert_array_equal(out.view("u4"), ref.view("u4"))


def test_complex_pairs_at_grid_and_pole_switches():
    # Probe both sides of the circular and hyperbolic half steps as well
    # as the denominator at which the double-angle quotient is retired.
    i = np.arange(1024)
    y = (i + .5) * (np.pi / 512)
    x = (i % 256 + .5) / 32
    h = np.linspace(2.**-179, .17, 256)
    pole = np.arccos(1/16 - np.cosh(2*h)) / 2
    phase = np.r_[y, y/2, pole, .25, 1., 2048., 4096., 2.**-180]
    scale = np.r_[x, x/2, h, 4., 8., 2.**-180, 4., 8.]
    phase[1::2] *= -1
    scale[2::4] *= -1
    z = np.concatenate([np.nextafter(phase, toward) + 1j*np.nextafter(scale, toward)
                        for toward in (-np.inf, np.inf)])
    expected = {}
    with g.ieee(64):
        for name in ("sin", "cos", "sinh", "cosh", "tan", "tanh"):
            args = z if not name.endswith("h") else z.imag + 1j*z.real
            reference = getattr(g, name)
            expected[name] = np.array([complex(reference(g.mpc(complex(v)))) for v in args])
            fn = getattr(cx, name)
            scalar = np.array([fn(complex(v)) for v in args])
            np.testing.assert_array_equal(scalar.view("u8"), expected[name].view("u8"))
            np.testing.assert_array_equal(fn(args).view("u8"), expected[name].view("u8"))
    paired = np.array([cx.sincos(complex(v)) for v in z])
    np.testing.assert_array_equal(paired.view("u8"),
                                  np.column_stack((expected["sin"], expected["cos"])).view("u8"))


def test_complex_axis_and_paired_output():
    # Mixing repair lanes with an aliased second result must not overwrite
    # inputs. Compare signed zero bits on the axes, including vector tails.
    xs = [0., -0., .25, -.75, 2., -4., 8., 9., 60., -2.**-200, 1e80]
    axis = np.array([complex(x, y) for y in (-0., 0.) for x in xs])
    z = np.concatenate([axis, 1j * axis, [.25 + .5j, -.5 + 1j, 1.5 - 2j]])
    with core.execution(simd="scalar"):
        ref = {name: getattr(cx, name)(z) for name in
               ("exp", "exp2", "expm1", "sin", "cos", "sinh", "cosh")}
    for name, expected in ref.items():
        np.testing.assert_array_equal(getattr(cx, name)(z).view("u8"), expected.view("u8"), err_msg=name)
    s, c = np.empty_like(z), z.copy()
    cx.sincos(c, out=(s, c))
    np.testing.assert_array_equal(s.view("u8"), ref["sin"].view("u8"))
    np.testing.assert_array_equal(c.view("u8"), ref["cos"].view("u8"))


@pytest.mark.parametrize("dtype,device", COMPLEX_CASES)
def test_complex_exp2_components(dtype, device):
    # Changes by a single step in just one component are visible even
    # when exp2(x) dominates a norm-based tolerance.
    info = np.finfo(dtype)
    rng = np.random.default_rng(205)
    x, y = rng.uniform(-2., 2., (2, 1025))
    x[::5] *= (info.maxexp - 1)/2
    y[::7] = np.ldexp(y[::7], rng.integers(0, info.maxexp - 1, len(y[::7])))
    y[::11] = rng.integers(-32, 32, len(y[::11])) * (np.pi/(2*np.log(2)))
    z = np.asarray(x + 1j*y, dtype)
    with g.context(precision=info.maxexp + 384):
        ln2 = g.log(2)
        expected = rounded_complex((g.exp(g.mpc(complex(v))*ln2) for v in z), dtype)
    word = "u4" if dtype == np.complex64 else "u8"
    got = cx.exp2(z, device=device)
    np.testing.assert_array_equal(got.view(word), expected.view(word))


@pytest.mark.parametrize("dtype,device", COMPLEX_CASES)
def test_complex_exp2_phase(dtype, device):
    info = np.finfo(dtype)
    real = np.float32 if dtype is np.complex64 else np.float64
    keys = [0, 5, 6, 7, 19, 20, 21, 24, 25, 32, 48, 53, 80, 100, 127, 256, 777, 1023]
    centers = np.array([2.**k for k in keys if k < info.maxexp], real)
    rng = np.random.default_rng(718)
    bins = np.arange(1, info.maxexp)
    samples = np.ldexp(rng.uniform(1., 2., bins.size).astype(real), bins)
    y = np.concatenate((centers, np.nextafter(centers, real(0)), np.nextafter(centers, real(np.inf)),
                        samples, [info.max])).astype(real)
    z = np.empty(y.size*2, dtype)
    z.imag = np.concatenate((y, -y))
    z.real = np.resize(np.array([0., .25, -.75, 1.5, -3.125]), z.size)
    # Rounding y*ln(2) to 256 bits before reduction would also lose
    # the quadrant in the reference for the largest binary64 inputs.
    with g.context(precision=info.maxexp + 512):
        log2 = g.log(2)
        expected = np.array([complex(g.exp(g.mpc(complex(v)) * log2)) for v in z], dtype)
    got = cx.exp2(z, device=device)
    limit = 4 if device == "cpu" else 16
    np.testing.assert_allclose(got, expected, rtol=limit*info.eps, atol=0)
    if device == "cpu":
        scalar = np.array([cx.exp2(v) for v in z], dtype=dtype)
        np.testing.assert_equal(got.view(real), scalar.view(real))


@pytest.mark.parametrize("dtype,device", COMPLEX_CASES)
def test_complex_exp2_scale(dtype, device):
    info = np.finfo(dtype)
    tiny = float(info.smallest_subnormal)
    big = info.maxexp
    z = np.array([complex(x, y) for x in (big, big+.5, big+1, big*2, info.minexp-1,
                                         info.minexp-info.nmant, 2300, -2300)
                  for y in (0., -0., tiny, -tiny, 1., -1.5, float(info.max))], dtype)
    with g.context(precision=info.maxexp+512), np.errstate(over="ignore"):
        expected = np.array([complex(g.exp(g.mpc(complex(v))*g.log(2))) for v in z], dtype)
    got = cx.exp2(z, device=device)
    for a, b in ((got.real, expected.real), (got.imag, expected.imag)):
        np.testing.assert_allclose(a, b, rtol=4*info.eps, atol=tiny)
        np.testing.assert_equal(np.signbit(a), np.signbit(b))


@pytest.mark.parametrize("dtype,device", COMPLEX_CASES)
def test_complex_overflow_product(dtype, device):
    real = np.float32 if dtype == np.complex64 else np.float64
    m = float(np.finfo(real).max)
    tiny = float(np.finfo(real).smallest_subnormal)
    a = np.array([complex(m, m), complex(m, -m), complex(m, m/2), complex(m, m),
                  complex(-m, 1), complex(m, tiny), complex(tiny, m)], dtype)
    b = np.array([2+2j, 3-3j, 2+4j, 2.5-2.5j, 2j, 2, 2j], dtype)
    # Slightly unequal products overflow too, but leave a finite nonzero residual.
    neighbors = np.nextafter(a[:4].real, real(0))
    a = np.concatenate((a, neighbors + 1j*a[:4].imag))
    b = np.concatenate((b, b[:4]))
    with g.context(precision=256), np.errstate(over="ignore"):
        expected = np.array([complex(g.mpc(complex(x))*g.mpc(complex(y))) for x, y in zip(a, b)], dtype)
    got = cx.multiply(a, b, device=device)
    np.testing.assert_array_equal(got.view(real), expected.view(real))


@pytest.mark.parametrize("dtype,device", COMPLEX_CASES)
def test_complex_exponential_components(dtype, device):
    real = np.float32 if dtype == np.complex64 else np.float64
    info = np.finfo(real)
    top = math.log(float(info.max))
    tiny = float(info.smallest_subnormal)
    z = np.array([complex(x, y) for x in (top-1, top+.1, top+1., top+5., top*2, 1600.)
                  for y in (0., -0., 1., -1., 1.56, tiny, -tiny, tiny*31.)], dtype)
    both = np.concatenate((z, -z))
    swapped = np.empty_like(both)
    swapped.real, swapped.imag = both.imag, both.real
    for op, ref, values in ((cx.exp, g.exp, both), (cx.expm1, lambda x: g.exp(x)-1, both),
                            (cx.sinh, g.sinh, both), (cx.cosh, g.cosh, both),
                            (cx.sin, g.sin, swapped), (cx.cos, g.cos, swapped)):
        with g.context(precision=256), np.errstate(over="ignore"):
            expected = np.array([complex(ref(g.mpc(complex(v)))) for v in values], dtype)
        got = op(values, device=device)
        # Check components separately. An infinite component would otherwise
        # give an infinite tolerance for its finite companion.
        np.testing.assert_allclose(got.view(real), expected.view(real), rtol=8*info.eps, atol=tiny,
                                   err_msg=op.__name__)


@pytest.mark.parametrize("dtype,device", COMPLEX_CASES)
def test_complex_tangent_poles(dtype, device):
    eps = np.finfo(dtype).eps
    poles = np.array([complex(side * math.pi / 2 + offset, height)
                      for side in (-1, 1)
                      for offset, height in ((0., eps), (eps, -eps), (.0125, -.075), (-.03125, .125))], dtype)
    with g.context(precision=256):
        for operation, reference, z in ((cx.tan, g.tan, poles), (cx.tanh, g.tanh, 1j*poles)):
            expected = [complex(reference(g.mpc(complex(v)))) for v in z]
            np.testing.assert_allclose(operation(z, device=device), expected, rtol=16*eps, atol=4*eps)


@pytest.mark.parametrize("dtype,device", REAL_CASES)
def test_remainder_boundaries(dtype, device):
    tiny = np.finfo(dtype).smallest_subnormal
    top = np.finfo(dtype).max
    x = np.array([1, 3, 5, 7, -3, -5, -4, -0., 0., top, -top, tiny, tiny*3, tiny*5, 1.5], dtype)
    y = np.array([2, 2, -2, -2, 2, -2, 2, -1., 1., tiny*3, 7., tiny*2, tiny*2, tiny*2, np.inf], dtype)
    expected = np.array([math.remainder(float(a), float(b)) for a, b in zip(x, y)], dtype)
    got = ar.ieee_remainder(x, y, device=device)
    np.testing.assert_array_equal(got, expected)
    np.testing.assert_array_equal(np.signbit(got), np.signbit(expected))
    invalid = ar.ieee_remainder(np.array([np.inf, 1, np.nan], dtype), np.array([1, 0, 1], dtype),
                                device=device)
    assert np.isnan(invalid).all()


@pytest.mark.parametrize("dtype,device", REAL_CASES)
def test_exact_semantics(dtype, device):
    x=np.array([-9.,-7.,-0.,0.,3.,8.,11.,np.inf,-np.inf,np.nan],dtype)
    y=np.full_like(x,3)
    with core.execution(device=device), np.errstate(all="ignore"):
        for op, ref in ((ar.negate,np.negative),(ar.isnan,np.isnan),(ar.isinf,np.isinf),
                        (ar.isfinite,np.isfinite),(ar.signbit,np.signbit)):
            np.testing.assert_array_equal(op(x),ref(x))
        for got,ref in zip(ar.divmod(x,y),np.divmod(x,y)):
            np.testing.assert_array_equal(got,ref)
            np.testing.assert_array_equal(np.signbit(got[:7]),np.signbit(ref[:7]))
        np.testing.assert_array_equal(ar.clip(x,-y,y),np.clip(x,-y,y))
        np.testing.assert_array_equal(ar.ieee_remainder(x[:7],y[:7]),
                                      [math.remainder(float(v),3.) for v in x[:7]])
        m,e=el.frexp(x)
        np.testing.assert_array_equal(el.scalbn(m,e),x)
        a,b=np.isfinite(x),np.signbit(x)
        for op in ("logical_and","logical_or","logical_xor"):
            np.testing.assert_array_equal(getattr(ar,op)(a,b),getattr(np,op)(a,b))
        np.testing.assert_array_equal(ar.logical_not(b),~b)
