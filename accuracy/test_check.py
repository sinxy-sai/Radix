"""Self-tests for the error metrics and acceptance rules."""

import math

import gmpy2 as g
import numpy as np
import pytest

from accuracy.check import Errors, ulps


@pytest.mark.parametrize("bits,dtype", [(32, np.float32), (64, np.float64)])
def test_ordered_steps(bits, dtype):
    tiny = float(np.finfo(dtype).smallest_subnormal)
    assert ulps(0., -0., bits) == 0
    assert ulps(-tiny, tiny, bits) == 2
    assert ulps(-1., np.nextafter(dtype(-1), dtype(-2)), bits) == 1


@pytest.mark.parametrize("name", ["constants", "sqrt"])
def test_strict_rounding_and_nonfinite_failures(name):
    metric = Errors(name, 64)
    metric.observe(1.0, g.mpfr(1), "exact")
    metric.observe(math.nextafter(1.0, 2.0), g.mpfr(1), "off by one")
    metric.observe(math.nan, g.mpfr(1), "unexpected NaN")
    assert metric.count == 3 and metric.failures == 2
    assert metric.max_ulp == 1 and metric.worst_ulp_case == "off by one"


def test_cancellation_cannot_pass_by_scale_alone():
    metric = Errors("dot", 64)
    metric.observe(0.0, g.mpfr(1), "lost one", scale=g.mpfr("2e16"))
    assert metric.failures == 1


def test_fft_cancellation_and_bad_sign():
    metric = Errors("fft", 64)
    metric.observe(1e-16, g.mpfr(0), "near zero", scale=g.mpfr(1))
    metric.observe(-1, g.mpfr(1), "sign", scale=g.mpfr(1))
    assert metric.failures == 1 and "sign" in metric.first_failure
