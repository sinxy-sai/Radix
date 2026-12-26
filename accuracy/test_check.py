"""Self-tests for the validation rules and reduction constants."""

import math
from pathlib import Path
import re

import gmpy2 as g
import numpy as np
import pytest

from radix import arithmetic, elementary
from accuracy.bounds import (check_margins, float_small_bounds, fused_bounds, log_bounds, log_cells, power_bounds,
                             scalar_bounds, trig_bounds, wide_constants, U)
from accuracy.check import cases, check_case, Errors, LIMITS, neighbors, REFERENCES, ulps, validate
from accuracy.compare_polynomials import compare
from accuracy.generate_tables import (CIRCULAR, HEADER, INVERSE, MINIMAX, REFINEMENT, approximations,
                                      generate, generate_circular, generate_inverse, generate_minimax,
                                      generate_refinement, generate_power, POWER, FUSED, generate_fused,
                                      SCALAR, generate_scalar, ATAN_GRID, generate_atan_grid)
from accuracy.quantize import quantize
from accuracy.remez import evaluate, remez
from accuracy.rounding import certified, same, trig_edges, power_edges


@pytest.mark.parametrize("bits,dtype", [(32, np.float32), (64, np.float64)])
def test_ordered_steps(bits, dtype):
    tiny = float(np.finfo(dtype).smallest_subnormal)
    assert ulps(0., -0., bits) == 0
    assert ulps(-tiny, tiny, bits) == 2
    assert ulps(-1., np.nextafter(dtype(-1), dtype(-2)), bits) == 1


def test_exact_and_classification_failures():
    metric = Errors("sqrt", 64)
    metric.observe(1.0, g.mpfr(1), "exact")
    metric.observe(math.nextafter(1.0, 2.0), g.mpfr(1), "off by one")
    metric.observe(math.nan, g.mpfr(1), "unexpected NaN")
    metric.observe(-math.inf, g.mpfr("inf"), "wrong infinity")
    metric.observe(math.nan, g.mpfr("nan"), "expected NaN")
    metric.observe(-0., g.mpfr(0), "wrong sign")
    assert metric.count == 6 and metric.failures == 4
    assert metric.max_ulp == 1 and metric.worst_ulp_case == "off by one"


def test_coverage():
    # The original MPFR suite checks every original real kernel without
    # relaxing its ULP limits. Mixed-output operations have separate oracles.
    names = set(arithmetic._REAL_KERNELS) | set(elementary._REAL_KERNELS)
    assert len(names) == 27
    assert names <= set(arithmetic.__all__) | set(elementary.__all__)
    assert names == set(REFERENCES) == set(LIMITS) - {"constants"}
    with np.errstate(all="ignore"):
        generated = [name for name, *_ in cases(np.float64, np.random.default_rng(3), 4)]
    assert sorted(generated) == sorted(names)


@pytest.mark.parametrize("name,limits", [
    ("sin", (2**-16, 2**-5, 4096.)), ("tan", (2**-16, 2**-5, 4096.)),
    ("asin", (2**-16, 2**-5, 0.984375)), ("atan", (2**-16, 2**-5, 15.)),
    ("expm1", (2**-25, 2**-10, 87.)), ("log1p", (2**-25, 2**-10)),
    ("log", (1-2**-10, 1., 1+2**-10)), ("log2", (1-2**-10, 1., 1+2**-10)),
    ("log10", (1-2**-10, 1., 1+2**-10)),
])
def test_single_switches(name, limits):
    fn = getattr(elementary, name)
    centers = [0., -0., *limits, *(-x for x in limits)]
    with np.errstate(all="ignore"):
        x = neighbors(centers, np.float32)
        batch = fn(x)
        for i, v in enumerate(x):
            target = certified(name, [v], 32)[0]
            assert same(fn(x[i:i+1])[0], target)
            assert same(batch[i], target)


def test_reduction_table():
    path = Path(__file__).resolve().parents[1] / "src/elementary/reduction.cpp"
    table = path.read_text(encoding="utf-8").split("two_over_pi{", 1)[1].split("}", 1)[0]
    limbs = [int(word, 16) for word in re.findall(r"0x[0-9a-f]+", table)]
    assert len(limbs) == 40
    with g.context(precision=1536):
        expected = round((2 / g.const_pi()) * (1 << 1280))
    assert sum(word << (32 * i) for i, word in enumerate(limbs)) == expected


def test_log_power_tables():
    assert HEADER.read_text(encoding="utf-8") == generate()
    assert CIRCULAR.read_text(encoding="utf-8") == generate_circular()
    assert ATAN_GRID.read_text(encoding="utf-8") == generate_atan_grid()
    assert INVERSE.read_text(encoding="utf-8") == generate_inverse()
    assert POWER.read_text(encoding="utf-8") == generate_power()
    assert FUSED.read_text(encoding="utf-8") == generate_fused()
    assert SCALAR.read_text(encoding="utf-8") == generate_scalar()


def test_analytic_bounds():
    wide_constants()
    assert max(log_bounds().values()) < g.mpq(502, 1000)
    for error, margin in (*trig_bounds().values(), *power_bounds().values(), *fused_bounds().values(),
                          *scalar_bounds().values(), *float_small_bounds().values()):
        assert error < margin
    with pytest.raises(ValueError, match="midpoint margin"):
        check_margins("double rotation_limit = 0x1.ffffp-54;", {"rotation": U / 4096})
    with pytest.raises(ValueError, match="remainder|head|packing"):
        broken = HEADER.read_text(encoding="utf-8").replace("0x1.0000000000000p+8", "0x1.fep+7", 1)
        log_cells(broken)


def test_log_cell_edges():
    # Include both sides of each rounding switch and the normal/subnormal seam.
    edges = 1 + np.arange(1, 1024) / 1024
    x = neighbors(np.concatenate([edges, edges / 2, edges * 2.**-1022,
                                  edges * 2.**-1023, [1 - 2.**-8, 1., 1 + 2.**-8]]), np.float64)
    mixed = np.array([-0., .5, -2.**-80, 1.e300, 2.**-8, -.75, -2.**-8, 53., 2.**-54])
    for name in ("log", "log2", "log10", "log1p"):
        fn = getattr(elementary, name)
        args = x if name != "log1p" else np.concatenate([mixed, neighbors(edges - 1, np.float64)])
        if name != "log1p":
            # Whole groups use the direct series. Move each boundary or
            # exception through the group and check the other three lanes.
            near = np.array([1. - 2.**-8, 1., 1. + 2.**-8, math.nextafter(1., 0.)])
            limits = [math.nextafter(near[0], 0.), math.nextafter(near[2], 2.),
                      -0., 0., -1., math.inf, -math.inf, math.nan, 2.**-1074,
                      math.nextafter(2.**-1022, 0.), 2.**-1022, np.finfo(float).max]
            groups = np.tile(near, (len(limits), 4, 1))
            for lane in range(4):
                groups[:, lane, lane] = limits
            args = np.concatenate([near, groups.ravel(), args])
        for arg, result in zip(args, fn(args), strict=True):
            target, _ = certified(name, [arg], 64)
            assert same(result, target) and same(fn(arg), target), (name, arg)


def test_short_log():
    # The single-precision kernel extracts ten fraction bits before widening.
    # Exercise every cell switch, 1 on both sides, and the normal cutoff.
    cuts = np.concatenate([1 + np.arange(1024)/1024, [np.finfo(np.float32).tiny]])
    x = neighbors(cuts, np.float32)
    for arg, value in zip(x, elementary.log(x), strict=True):
        target, _ = certified("log", [arg], 32)
        assert same(value, target), arg

    # Keep the full group inside the direct interval and put the adjacent
    # out-of-range input in the single-element table path.
    for edge, outside in ((1 - 2.**-8, 0.), (1 + 2.**-8, 2.)):
        edge = np.float32(edge)
        x = np.array([1., edge, 1. + 2.**-23, 1. - 2.**-23, np.nextafter(edge, np.float32(outside))],
                     dtype=np.float32)
        for arg, value in zip(x, elementary.log(x), strict=True):
            target, _ = certified("log", [arg], 32)
            assert same(value, target), arg

    # These logs straddle binary32 rounding midpoints at the guard scale.
    # Rotate through the single-element remainder as well as full groups.
    # Include normal and subnormal inputs on both sides of the table guard.
    hard = np.array([0x3f7ffffe, 0x3f800006, 0x3fc0df69, 0x41825125, 0x0080300f,
                     0x57c01fc0, 0x451ffebe, 0x0002f4de, 0x00132655],
                    dtype=np.uint32).view(np.float32)
    # Two- and three-element groups must ignore inactive lanes, even when
    # a duplicated lane needs repair. Also cross each direct-series limit.
    direct = neighbors([1. - 2.**-8, 1., 1. + 2.**-8], np.float32)
    cases = np.concatenate((hard, direct, np.array(
        [-0., 0., -1., np.nan, np.inf, -np.inf, np.finfo(np.float32).smallest_subnormal,
         np.finfo(np.float32).tiny, np.finfo(np.float32).max], dtype=np.float32)))
    for n in (1, 2, 3):
        for lane in range(n):
            for arg in cases:
                x = np.array([1., 1. + 2.**-23, 1. - 2.**-24], dtype=np.float32)[:n]
                x[lane] = arg
                for a, value in zip(x, elementary.log(x), strict=True):
                    target, _ = certified("log", [a], 32)
                    assert same(value, target), (n, lane, a)

    # Normalize each possible leading-bit position of a subnormal.
    # Mix these with exceptional lanes and values close to rounding midpoints.
    bits = np.array([u for i in range(23) for u in (1 << i, (2 << i) - 1)],
                    dtype=np.uint32)
    mixed = np.concatenate((hard, cases, bits.view(np.float32)))
    expected = np.array([certified("log", [v], 32)[0] for v in mixed], dtype=np.float32)
    for n in (2, 3, 6, 7, 8, 9, 10, 11, 16, 31, 32, 33, 65, 131):
        for offset in range(0, len(mixed), n):
            x = np.resize(np.roll(mixed, -offset), n)
            target = np.resize(np.roll(expected, -offset), n)
            for j, (value, ref) in enumerate(zip(elementary.log(x), target, strict=True)):
                assert same(value, ref), (n, offset, j, x[j])

    for n in range(5, 33, 4):
        x = np.resize(hard, n)
        for arg in hard:
            x[-1] = arg
            target, _ = certified("log", [arg], 32)
            assert same(elementary.log(x)[-1], target), (n, arg)
    for arg, value in zip(hard, elementary.log(hard), strict=True):
        target, _ = certified("log", [arg], 32)
        assert same(value, target), arg

    # Exercise direct, mixed and exceptional groups through the last element.
    near = [math.nextafter(1., 0.), 1., math.nextafter(1., 2.), 1. + 2.**-8]
    limits = [-0., 0., -1., math.nan, math.inf, 2.**-1074, 2.**-1022, np.finfo(float).max]
    for n in range(1, 34):
        x = np.resize(near, n)
        for j in range(min(5, n+1)):
            if j:
                x[-j] = limits[(n+j) % len(limits)]
            for arg, value in zip(x, elementary.log(x), strict=True):
                target, _ = certified("log", [arg], 64)
                assert same(value, target), (n, j, arg)


def test_fused_power_seams():
    # All new exp cells, the normal-scale limits and both sides of
    # the direct series. Include the exact and adjacent pow cutoffs.
    cuts = (np.arange(-512, 512) + .5)/512
    switches = [-1022., -700., -18., -2.**-8, -2.**-11, -0., 2.**-11, 2.**-8, 700., 1022.]
    for name in ("exp", "exp2", "expm1", "log1p"):
        fn = getattr(elementary, name)
        scale = 1. if name == "exp2" else math.log(2.)
        x = neighbors(np.concatenate((cuts*scale, switches)), np.float64)
        if name == "log1p":
            x = x[x > -1]
        for arg, value in zip(x, fn(x), strict=True):
            target, _ = certified(name, [arg], 64)
            assert same(fn(arg), target) and same(value, target), (name, arg)

    # The low part of y*log(x) can exceed half a cell. Probe the
    # widest log reductions on both sides of 1 at the largest fast y.
    x = np.concatenate((1 + np.arange(1024)/1024, .5 + np.arange(1024)/2048))
    for y in (1024., -1024., math.nextafter(1024., math.inf)):
        for base, value in zip(x, elementary.pow(x, y), strict=True):
            target, _ = certified("pow", [base, y], 64)
            assert same(elementary.pow(base, y), target) and same(value, target), (base, y)


def test_scalar_power_seams():
    # Exercise every 1024-cell scalar reduction, both signs of the
    # index, and the normal scale cutoffs. Use MPFR independently of
    # the scalar and vector kernels, which may use different grids.
    with g.context(precision=256, round=g.RoundToNearest):
        step = g.log(g.mpfr(2))/1024
        cuts = [float((k*1024+i+.5)*step) for k in (-1009, -1, 0, 1008) for i in range(1024)]
        minus = [float((k*1024+i+.5)*step) for k in (-12, -1, 0, 45) for i in range(1024)]
        decades = [float(g.mpfr(10)**i) for i in range(-323, 309)]
    powers = np.ldexp(np.ones(2046), np.arange(-1022, 1024))
    binary_cuts = [k + (i + .5)/1024 for k in (-1021, -1, 0, 1020) for i in range(1024)]
    mantissas = 1 + np.arange(1024)/1024
    for name, points in (("exp", cuts), ("exp2", [*binary_cuts, -1021., 1021.]),
                         ("expm1", [*minus, -8.5, 32., -2.**-8, 2.**-8]),
                         ("log", powers), ("log2", np.concatenate((powers, mantissas, mantissas/2))),
                         ("log10", np.concatenate((decades, powers)))):
        fn = getattr(elementary, name)
        x = neighbors(points, np.float64)
        for arg, value in zip(x, fn(x), strict=True):
            target, _ = certified(name, [arg], 64)
            assert same(fn(arg), target) and same(value, target), (name, arg)


def test_power_lane_repair():
    # Shift each difficult input through every AVX2 position. Neighbors
    # must survive partial scalar repair, including in a short final group.
    for name, difficult in (("expm1", [-0., 2.**-52, -37., 709.75]),
                            ("exp", [2.**-53, -745., -700., 700., 709.78, math.inf, -math.inf, math.nan]),
                            ("log1p", [-0., -2.**-52, 2.**-11, .625, .2, 2.**60,
                                       math.nextafter(-1., 0.)])):
        fn = getattr(elementary, name)
        for value in difficult:
            for lane in range(4):
                args = np.array([.17, -.75, 1.5, .375, value])
                args[lane] = value
                for x, actual in zip(args, fn(args), strict=True):
                    target, _ = certified(name, [x], 64)
                    assert same(actual, target) and same(fn(x), target), (name, lane, x)


def test_rotation_seams():
    # All 512 phases near both ends of the fast interval. Probe the
    # switch to the next cell and the cancellation fallback near the axis.
    end = int(2**20 * 512 / math.pi)
    n = np.concatenate([np.arange(1, 513), np.arange(667033, 667545), np.arange(end-511, end+1)])
    angles = n * (math.pi / 512)
    x = neighbors(np.concatenate([angles, angles + math.pi / 1024, angles - 2.**-27,
                                  angles + 2.**-27, angles - 2.**-18, angles + 2.**-18,
                                  angles - 2.**-16, angles + 2.**-16,
                                  [2.**-27, 2.**-7, 4096., 2.**20]]), np.float64)
    x[::2] *= -1
    # All sixteen choices of sin/cos series across four independent lanes.
    phases = np.array([[(-1)**i * (.125*(i+1) + ((mask >> i) & 1)*math.pi/2)
                        for i in range(4)] for mask in range(16)])
    x = np.concatenate([phases.ravel(), x])
    for name in ("sin", "cos", "tan"):
        fn = getattr(elementary, name)
        for arg, result in zip(x, fn(x), strict=True):
            target, _ = certified(name, [arg], 64)
            assert same(result, target) and same(fn(arg), target), (name, arg)


def test_large_angle_exponents():
    # Cover every shift of the moving 2/pi window and both significand edges.
    mantissas = np.array([1., 1.2345, math.nextafter(2., 1.)])
    angles = np.ldexp(np.tile(mantissas, 1024), np.repeat(np.arange(1024), 3))
    angles[::2] *= -1
    for name in ("sin", "cos", "tan"):
        fn = getattr(elementary, name)
        for arg, result in zip(angles, fn(angles), strict=True):
            target, _ = certified(name, [arg], 64)
            assert same(fn(arg), target) and same(result, target), (name, arg)


def test_float_atan_cells():
    grid = [(1 + i/64)*2.**k - 1 for k in range(4) for i in range(65)]
    x = neighbors(grid, np.float32)
    args = np.concatenate([x, -x])
    for arg, value in zip(args, elementary.atan(args), strict=True):
        target, _ = certified("atan", [float(arg)], 32)
        assert same(value, target), arg


def test_inverse_seams():
    # 1-x loses a bit near zero. Sample all binade transitions of that
    # index, the switch to half angles and the corresponding reciprocals.
    cells = np.concatenate([1 - (1 - np.arange(64)/128)/2**k for k in range(4)])
    ends = [0., 2.**-537, 2.**-55, 2.**-27, .5, 15/16, math.nextafter(1., 0.), 1.]
    axes = neighbors(np.concatenate([cells, ends]), np.float64)
    ratios = np.arange(1, 129)/128
    slopes = neighbors(np.concatenate([ratios, 1/ratios, [2.**-27, 2.**55]]), np.float64)
    # Check the actual transition in fl(1+|x|) as well as each center.
    grid = np.concatenate([(1 + np.arange(128)/128)*2.**k - 1 for k in range(8)] + [[255.]])
    switches = grid - ((1+grid) - np.nextafter(1+grid, -np.inf))/2
    edges = neighbors(np.concatenate([grid, switches, [2.**54]]), np.float64)
    mixed = [1., math.inf, 2.**-1074, math.nan, 1.e300, 3., -0., .75]
    for name, x in (("atan", np.concatenate([mixed, slopes, edges])), ("asin", axes), ("acos", axes)):
        fn = getattr(elementary, name)
        args = np.concatenate([x, -x])
        for arg, value in zip(args, fn(args), strict=True):
            target, _ = certified(name, [arg], 64)
            assert same(value, target) and same(fn(arg), target), (name, arg)
    for sign in (1., -1.):
        y = np.concatenate([slopes, -slopes])
        d = np.full_like(y, sign)
        for a, b, result in zip(y, d, elementary.atan2(y, d), strict=True):
            target, _ = certified("atan2", [a, b], 64)
            assert same(result, target) and same(elementary.atan2(a, b), target), (a, b)


def test_short_inverse():
    # Off-center scalar cells, the half-angle cutoff, and the tiny-input
    # shortcut in every active lane of the one- to three-element path.
    edges = [1 - (1 - i/128)/2**level for level in (4, 5) for i in range(64)]
    tiny = neighbors([0., 2.**-55, .5, *edges, 63/64, 1.], np.float64)
    difficult = [float.fromhex(h) for h in ("0x1.242596721274ep-1", "0x1.541d938051370p-1")]
    cases = np.concatenate([tiny, -tiny, difficult, [np.nan, np.inf, -np.inf]])
    reference = [(arg, certified("acos", [arg], 64)[0]) for arg in cases]
    for n in (1, 2, 3):
        for j in range(n):
            x = np.array([.25, -.625, .875])[:n]
            for arg, target in reference:
                x[j] = arg
                result = elementary.acos(x)
                assert same(result[j], target), (n, j, arg)

    # Both signs in each half-angle lane, including the smallest nonzero z.
    for k in (7, 8, 16, 32, 50, 53):
        right = 1. - 2.**-k
        left = -np.nextafter(63/64, 1.)
        for args in ([left, right], [right, left, right], [right, right], [left, left]):
            for x, y in zip(args, elementary.acos(np.array(args)), strict=True):
                assert same(y, certified("acos", [x], 64)[0]), x

    # Near binary32 rounding midpoints, at the polynomial floor, and on
    # both sides of the half-angle split. Rotate through the overlap.
    hard = np.array([0x3e7bf806, 0xbee98d71, 0xbde1ffbc, 0x3f12a599, 0x3f31e36f],
                    dtype=np.uint32).view(np.float32)
    cuts = neighbors([0., 2.**-26, -2.**-26, -.5, .5, -1., 1.], np.float32)
    for group in (hard, cuts):
        for i in range(len(group)):
            x = np.roll(group, i)[:5]
            for arg, value in zip(x, elementary.acos(x), strict=True):
                target, _ = certified("acos", [arg], 32)
                assert same(value, target), arg

    # Overlap a valid group and a group requiring scalar repair in
    # both orders. The endpoint and NaN must survive the final store.
    for name in ("acos", "atan"):
        fn = getattr(elementary, name)
        inputs = [-0., -.5, .25, math.nextafter(1., 0.), -.75, .875, math.nextafter(.5, 1.)]
        limits = [1., -1., math.nan, math.inf, 255., 2.**54, 2.**-1074]
        for n in range(4, 34):
            x = np.resize(inputs, n)
            for j in range(5):
                if j:
                    x[-j] = limits[(n+j) % len(limits)]
                for arg, value in zip(x, fn(x), strict=True):
                    target, _ = certified(name, [arg], 64)
                    assert same(value, target), (name, n, j, arg)


def test_trig_midpoints():
    for (_, name), args in trig_edges().items():
        fn = getattr(elementary, name)
        for i, values in enumerate(zip(*args, strict=True)):
            if i < 3:
                with g.context(precision=256):
                    y = REFERENCES[name](*(g.mpfr(float(x)) for x in values))
                    spacing = g.mpfr(2)**(g.get_exp(y)-53)
                    assert abs(abs(y - float(y))/spacing - .5) < 2**-40
            target, _ = certified(name, values, 64)
            assert same(fn(*values), target), (name, values)
            batch = fn(*(np.full(5, x) for x in values))
            assert all(same(v, target) for v in batch), (name, values)


def test_power_midpoints():
    for (_, name), args in power_edges().items():
        fn = getattr(elementary, name)
        with np.errstate(all="ignore"):
            results = fn(*args)
        for values, result in zip(zip(*args, strict=True), results, strict=True):
            target, _ = certified(name, values, 64)
            assert same(fn(*values), target) and same(result, target), (name, values)
    for i in range(1, 32, 2):
        # Odd powers on a half-step of the subnormal grid exercise both
        # possible even neighbors and restoration of the sign of zero.
        for sign in (-1., 1.):
            x = sign*i*2.**-215
            target, _ = certified("pow", (x, 5.), 64)
            assert same(elementary.pow(x,5.), target)
            assert all(same(v,target) for v in elementary.pow(np.full(5,x),5.))


def test_extreme_angle_ratios():
    for power in (-1040, -501, -500, 500, 501, 1023):
        x = 2.**power
        for y in neighbors([x/3, x], np.float64):
            for d in (-x, x):
                target, _ = certified("atan2", [y, d], 64)
                assert same(elementary.atan2(y, d), target), (y, d)


def test_minimax_coefficients():
    assert MINIMAX.read_text(encoding="utf-8") == generate_minimax()


def test_equal_degree_comparison():
    with g.context(precision=256, round=g.RoundToNearest):
        for spec in approximations():
            taylor, minimax, taylor64, minimax64, plain, refined = compare(*spec, intervals=1024)
            assert 0 < minimax < taylor, spec[0]
            assert 0 < minimax64 < taylor64, spec[0]
            assert 0 < refined < plain, spec[0]


def test_binary64_search_grid():
    # The optimum of this linear tail already lies on the coefficient grid.
    with g.context(precision=256, round=g.RoundToNearest):
        line = lambda x: 1 + x
        for size in (31, 32):
            assert quantize(line, g.mpfr(-1), g.mpfr(1), [1., 1.], size) == [1., 1.]
        with pytest.raises(ValueError):
            quantize(line, g.mpfr(-1), g.mpfr(1), [1., 1.], 0)


def test_minimax_error():
    # Check the high-precision alternant independently of the rounded table.
    # Converting coefficients to binary64 can dominate the approximation error.
    with g.context(precision=256, round=g.RoundToNearest):
        for name, fn, lo, hi, count in approximations():
            poly, extrema = remez(fn, lo, hi, count)
            assert len(extrema) == count + 1
            assert all(a < b for a, b in zip(extrema, extrema[1:]))
            peaks = [fn(x) - evaluate(poly, x) for x in extrema]
            assert all(a * b < 0 for a, b in zip(peaks, peaks[1:])), name
            peak = max(map(abs, peaks))
            assert peak / min(map(abs, peaks)) - 1 < g.exp2(-43), name
            rounded = quantize(fn, lo, hi, poly)
            for i in range(1025):
                x = lo + (hi - lo) * i / 1024
                truth = fn(x)
                assert abs(truth - evaluate(poly, x)) <= peak * (1 + g.exp2(-42)), name
                assert abs(x**3 * (truth - evaluate(rounded, x))) < g.exp2(-63), name


def test_compensated_rounding():
    """Inputs where dev1 missed the nearest double. Exercise full lanes and the tail."""
    regressions = {
        "sin": ("0x1.e8574890da1f6p-1",),
        "cos": ("0x1.c74c1a39f2c58p-2",),
        "tan": ("-0x1.69d51c92e1dc0p-1",),
        "atan": ("-0x1.939c4502c3978p-2",),
        "atan2": ("0x1.0a3c2eb13aeecp-1", "0x1.a923084e088dep-1"),
        "asin": ("0x1.c5831cedeb564p-2",),
        "acos": ("0x1.242596721274ep-1",),
        "exp": ("0x1.472a9ba15de20p-4",),
        "exp2": ("-0x1.8d2ceee6eb41cp-2",),
        "expm1": ("-0x1.ecc26d8ccb072p-1",),
    }
    with g.context(precision=256, round=g.RoundToNearest):
        for name, encoded in regressions.items():
            args = tuple(map(float.fromhex, encoded))
            target = float(REFERENCES[name](*map(g.mpfr, args)))
            fn = getattr(elementary, name)
            assert fn(*args) == target, name
            assert np.all(fn(*(np.full(5, x) for x in args)) == target), name


def test_certified_rounding():
    # At 64-bit working precision the bounds straddle the rounding break.
    for bits, p in ((32, 24), (64, 53)):
        value, precision = certified("exp", [2.**-p], bits)
        assert value == 1. + 2.**(1-p)
        if bits == 64:
            assert precision > 64
    assert same(certified("sin", [-0.], 64)[0], -0.)
    assert not same(-0., 0.)
    assert same(certified("acos", [2.], 32)[0], math.nan)
    assert certified("exp2", [-1075.], 64)[0] == 0.
    assert certified("exp2", [-149.], 32)[0] == 2.**-149
    assert certified("exp2", [1024.], 64)[0] == math.inf


def test_refined_rounding():
    assert REFINEMENT.read_text(encoding="utf-8") == generate_refinement()
    # Failures found with MPFR-directed bounds and independent stress seeds.
    regressions = [
        ("sin", "-0x1.11fbb81e3945ap+19"),
        ("cos", "-0x1.442c3fd1baa26p+510"),
        ("tan", "-0x1.c653e75735b56p+18"),
        ("asin", "-0x1.3b2183a6d5150p-1"),
        ("asin", "-0x1.b26c6a6d630b8p-2"),
        ("acos", "0x1.541d938051370p-1"),
        ("atan", "0x1.102b680bbe5b8p-1"),
        ("atan2", "0x1.102b680bbe5b8p-1", "0x1p0"),
        ("log1p", "-0x1.7bd44ebcbb068p-53"),
        ("log", "0x1.fdf3a692dbc29p-1"),
        ("log2", "0x1.017e7e289cbeep+0"),
        ("log1p", "-0x1.062cb6921eb80p-8"),
        ("pow", "0x1.78ea43fb2e176p-1", "0x1.836e2e8ae8348p+6"),
        ("pow", "0x1.027851fc5dcbep+0", "0x1.cbe66e2901503p+14"),
    ]
    for name, *encoded in regressions:
        args = tuple(map(float.fromhex, encoded))
        target, _ = certified(name, args, 64)
        fn = getattr(elementary, name)
        assert same(fn(*args), target), name
        assert np.all(fn(*(np.full(4, x) for x in args)) == target), name
        # One difficult lane among ordinary values, then the scalar tail.
        vectors = [np.array([.25, x, .5, .75, x]) for x in args]
        assert all(same(value, target) for value in fn(*vectors)[[1, 4]]), name


def test_fast_paths():
    """Compare scalar shortcuts and full vector kernels on the same inputs."""
    rng = np.random.default_rng(404)
    transitions = [s * 2.**i for s in (-1, 1) for i in (-55, -54, -53, -52, -27, -8, -7, -6)]
    edge = neighbors([*transitions, -0., 0.], np.float64)
    x = np.concatenate([edge, rng.uniform(-1/128, 1/128, 2048)])
    one = np.concatenate([1 + x, neighbors([1 - 1/256, 1., 1 + 1/256], np.float64)])
    with g.context(precision=256, round=g.RoundToNearest):
        for name in ("sin", "cos", "tan", "atan", "exp", "expm1", "exp2", "log", "log2", "log10", "log1p", "pow"):
            fn = getattr(elementary, name)
            args = [one] if name in ("log", "log2", "log10", "pow") else [x]
            if name == "pow":
                args.append(rng.uniform(-4, 4, len(one)))
            batch = fn(*args)
            for value, *inputs in zip(batch, *args, strict=True):
                scalar = fn(*inputs)
                reference = REFERENCES[name](*(g.mpfr(float(t)) for t in inputs))
                assert scalar == value and np.signbit(scalar) == np.signbit(value), (name, inputs)
                assert ulps(value, float(reference), 64) <= LIMITS[name], (name, inputs)


def test_quotient_and_exp_centers():
    # At x near n*ln(2)/32 the first subtraction can be smaller than
    # the low product. Include neighbors and both ends of the range.
    with g.context(precision=256):
        centers = [float(i*g.log(g.mpfr(2))/32) for i in
                   (-34400, -32704, -1754, -65, -33, -1, 1, 31, 65, 32735, 32768)]
    x = neighbors(centers, np.float64)
    ratios = neighbors([2.**i for i in (-55, -54, -53, -30, -29, -1)], np.float64)
    for name, args in [("exp", (x,)), ("expm1", (x,)),
                       ("atan2", (ratios, np.full_like(ratios, .8125)))]:
        fn = getattr(elementary, name)
        for result, *values in zip(fn(*args), *args, strict=True):
            target, _ = certified(name, values, 64)
            assert same(fn(*values), target) and same(result, target), (name, values)


def test_power_rounding():
    # Ordinary and extreme products that previously rounded one step away.
    pairs = [
        ("0x1.7c5f153af7b10p+2", "-0x1.5f24f8e2544e6p+1"),
        ("0x1.000000a9f294ep+0", "-0x1.5918dfa4cdd82p+32"),
        ("0x1.03aa27c5a3c1ap+0", "-0x1.584fa293983a7p+15"),
        ("0x1.ff05df53af88cp-1", "-0x1.6ae06b0a785edp+18"),
        ("0x1.01520c2ced914p+0", "0x1.0d72bc865e53bp+17"),
    ]
    with g.context(precision=256, round=g.RoundToNearest):
        for a, b in pairs:
            x, y = float.fromhex(a), float.fromhex(b)
            expected = float(g.mpfr(x)**g.mpfr(y))
            assert elementary.pow(x, y) == expected
            assert np.all(elementary.pow(np.full(5, x), y) == expected)


def test_stress_suite():
    rows = validate(64, 728, stress=True)
    assert {r.name for r in rows} == {"log", "pow", "sin", "cos", "tan", "atan", "atan2",
                                     "asin", "acos", "exp", "exp2", "expm1"}
    assert sum(r.count for r in rows) == 46 * 64
    assert all(r.bits == 64 and r.failures == 0 for r in rows)


def test_reduction_boundaries():
    """Probe both sides of the switches with MPFR, separately from the timing corpus."""
    def verify(name, *args):
        row = Errors(name, 64)
        check_case(row, *args)
        assert row.failures == 0, row.first_failure

    with g.context(precision=256, round=g.RoundToNearest), np.errstate(all="ignore"):
        grid = 1 + np.arange(129) / 128
        x = neighbors(np.concatenate([grid, grid / 2, grid * 2.**-1022]), np.float64)
        for name in ("log", "log2", "log10"):
            verify(name, x)
        verify("log1p", x - 1)
        for name in ("exp", "exp2", "expm1"):
            scale = 1. if name == "exp2" else math.log(2)
            grid = np.arange(-64, 65) / 32
            switches = [-1075., -1022., -54., 0., 1023., 1024.]
            for k in switches:
                points = np.concatenate([grid, grid + 1 / 64]) + k
                verify(name, neighbors(points * scale, np.float64))
        # Large products magnify a small error in either log or exp reduction.
        verify("pow", x, np.full_like(x, 511.25))
        verify("pow", x, np.full_like(x, -511.25))
        y = neighbors(np.arange(-64, 65) / 32 + 0.5 / 32, np.float64)
        verify("pow", np.full_like(y, 2.), y)
        x = neighbors([1. + s * 2.**-i for s in (-1, 1) for i in range(4, 54)], np.float64)
        for target in (-1075., -1022., -1., 1., 1023., 1024.):
            verify("pow", x, target / np.log2(x))
        angles = neighbors([k * math.pi / 4 for k in range(-200, 201)] +
                           [2.**20, math.pi / 2 + 2.**-27, math.pi / 2 - 2.**-27,
                            float.fromhex("0x1.6c6cbc45dc8dep+5"), np.finfo(float).max], np.float64)
        # Large n tests both halves of the three-part pi/2 reduction.
        n = np.arange(1, 667545, 1021, dtype=np.float64)
        seams = neighbors(np.concatenate([n * (math.pi / 2) + delta for delta in
                                          (-2.**-27, 2.**-27, math.pi / 4)]), np.float64)
        for name in ("sin", "cos", "tan"):
            verify(name, np.concatenate([angles, seams, -seams]))
        sides = neighbors([-1., -.5, -0., .5, 1., math.sqrt(2.) - 1], np.float64)
        for name in ("asin", "acos", "atan"):
            verify(name, sides)
        for scale in (2.**-1022, 1., 2.**1023):
            verify("atan2", sides * scale, np.full_like(sides, -scale))
