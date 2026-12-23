"""Self-tests for the validation rules and reduction constants."""

import math
from pathlib import Path
import re

import gmpy2 as g
import numpy as np
import pytest

from radix import arithmetic, elementary
from accuracy.check import cases, check_case, Errors, LIMITS, neighbors, REFERENCES, ulps, validate
from accuracy.generate_tables import HEADER, generate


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
    names = (set(arithmetic.__all__) - {"BigInt", "FixedPoint"}) | set(elementary.__all__)
    assert names == set(REFERENCES) == set(LIMITS) - {"constants"}
    with np.errstate(all="ignore"):
        generated = [name for name, *_ in cases(np.float64, np.random.default_rng(3), 4)]
    assert sorted(generated) == sorted(names)


def test_reduction_table():
    path = Path(__file__).resolve().parents[1] / "src/elementary/reduction.cpp"
    table = path.read_text(encoding="utf-8").split("two_over_pi{", 1)[1].split("}", 1)[0]
    limbs = [int(word, 16) for word in re.findall(r"0x[0-9a-f]+", table)]
    assert len(limbs) == 40
    with g.context(precision=1536):
        expected = int((2 / g.const_pi()) * (1 << 1280))
    assert sum(word << (32 * i) for i, word in enumerate(limbs)) == expected


def test_log_power_tables():
    assert HEADER.read_text(encoding="utf-8") == generate()


def test_stress_suite():
    rows = validate(64, 728, stress=True)
    assert {r.name for r in rows} == {"log", "pow", "sin", "cos", "tan", "atan", "atan2", "asin", "acos"}
    assert sum(r.count for r in rows) == 28 * 64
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
        for name in ("sin", "cos", "tan"):
            verify(name, angles)
        sides = neighbors([-1., -.5, -0., .5, 1., math.sqrt(2.) - 1], np.float64)
        for name in ("asin", "acos", "atan"):
            verify(name, sides)
        for scale in (2.**-1022, 1., 2.**1023):
            verify("atan2", sides * scale, np.full_like(sides, -scale))
