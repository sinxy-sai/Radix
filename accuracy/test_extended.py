"""Independent MPFR and MPC references for real and complex elementary functions."""
import math

import gmpy2 as g
import numpy as np
import pytest

from accuracy.check import REFERENCES, ulps
from accuracy.extended import complex_cases, real_cases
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
        # Device math libraries have a separate error budget.
        worst = max(ulps(float(a), b, bits) for a, b in zip(got, expected))
        print(bits, name, worst)
        limit = 0 if device == "cpu" or name == "fma" else (2 if name == "hypot" else 3)
        if worst > limit:
            failures.append((name, worst, limit))
    assert not failures, failures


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


def rounded_complex(values, dtype):
    # Extract both components in the original MPC context. Accessing
    # .real or .imag under a narrower exponent range can round early.
    pairs = [(z.real, z.imag) for z in values]
    with g.ieee(np.finfo(dtype).bits):
        return np.array([complex(+x, +y) for x, y in pairs], dtype)


def check_complex_components(name, z, expected):
    fn = getattr(cx, name)
    word = "u4" if z.dtype == np.complex64 else "u8"
    for simd in ("auto", "scalar"):
        with core.execution(simd=simd):
            out = z.copy()
            assert fn(out, out=out) is out
            graph = tensor.plan(fn(tensor.lazy(z)), device="cpu")
            for actual in (out, graph(), fn(z[::-1])[::-1]):
                bits = np.ascontiguousarray(actual).view(word)
                np.testing.assert_array_equal(bits, expected.view(word), err_msg=f"{name} {simd}")


@pytest.mark.parametrize("name", ["tan", "tanh"])
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_complex_tangent_rounding(name, dtype):
    rng = np.random.default_rng(1919)
    random = rng.uniform(-8., 8., (2049, 2)).view(np.complex128).ravel()
    info = np.finfo(dtype)
    poles = np.pi * (np.arange(-16, 16) + .5)
    near = [complex(x, y) for x in np.r_[poles, np.nextafter(poles, 0.)]
            for y in (0., -0., info.smallest_subnormal, -info.tiny, 2.**-50, -.25)]
    tail = [complex(x, y) for x in (0., -0., info.smallest_subnormal, -.5, 2., 1e20)
            for y in (-375., -40., 8., 41., 53., 352., 371.)]
    z = np.asarray([*random, *near, *tail, -1.0533133192522093-.3483595772451191j,
                    1.1947611029628655+.46241086794370556j], dtype)
    if name == "tanh":
        z = np.asarray([complex(v.imag, v.real) for v in z], dtype)
    rng.shuffle(z)
    with g.context(precision=384):
        ref = rounded_complex((getattr(g, name)(g.mpc(complex(v))) for v in z), dtype)
    check_complex_components(name, z, ref)


@pytest.mark.parametrize("name", ["log", "log1p", "log2", "log10"])
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_complex_log_rounding(name, dtype):
    rng = np.random.default_rng(2842)
    info = np.finfo(dtype)
    edge = [0., -0., info.smallest_subnormal, -info.tiny, 2.**-53, 2.**-24, .125, -.25, .5,
            np.nextafter(1., 0.), 1., -1., -2., 8., info.max]
    data = [complex(x, y) for x in edge for y in edge]
    data.extend([.125+.25j, 1.828492775214234-.8720612895625748j,
                 complex(2.**-53, info.tiny), complex(info.tiny, math.sqrt(info.smallest_subnormal))])
    theta = rng.uniform(-np.pi, np.pi, 257)
    data.extend(np.cos(theta) + 1j*np.sin(theta) - (name == "log1p"))
    small = np.exp2(-np.arange(4, 1-info.minexp//2, 5))
    data.extend(-.5*small*small + 1j*small if name == "log1p" else 1 + 1j*small)
    data.extend(rng.uniform(-2., 2., (1027, 2)).view(np.complex128).ravel())
    z = np.asarray(data, dtype)
    rng.shuffle(z)
    with g.context(precision=2*info.maxexp + 320):
        divisor = g.log(int(name[3:])) if name in ("log2", "log10") else 1

        def reference(v):
            a = g.mpc(complex(v))
            if name == "log1p":
                a = g.mpc(1+a.real, a.imag)
            t = g.log(a)
            return g.mpc(t.real/divisor, t.imag/divisor)

        ref = rounded_complex(map(reference, z), dtype)
    check_complex_components(name, z, ref)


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
