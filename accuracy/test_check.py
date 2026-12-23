"""Self-tests for the validation rules and reduction constants."""

import math
from pathlib import Path
import re

import gmpy2 as g
import numpy as np
import pytest

from radix import arithmetic, elementary
from accuracy.check import cases, Errors, LIMITS, REFERENCES, ulps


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
