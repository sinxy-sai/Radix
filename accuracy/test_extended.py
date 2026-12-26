"""Independent references for dev19, separate from the original 27 real kernels."""
import math

import gmpy2 as g
import numpy as np
import pytest

from accuracy.check import ulps
from accuracy.extended import complex_cases, real_cases
from radix import arithmetic as ar, complex as cx, core, elementary as el, gpu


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
    assert set(ar.__all__) - set(ar._REAL_KERNELS) - {"BigInt", "FixedPoint"} == set("""
        negate rint copysign nextafter fma floor_divide remainder ieee_remainder divmod
        minimum maximum fmin fmax clip isfinite isnan isinf signbit equal not_equal
        less less_equal greater greater_equal logical_and logical_or logical_xor logical_not where
    """.split())
    assert set(el.__all__) - set(el._REAL_KERNELS) == set("""
        hypot cbrt sinh cosh tanh asinh acosh atanh sinpi cospi sincos frexp ldexp modf scalbn
    """.split())


@pytest.mark.parametrize("dtype,device", REAL_CASES)
def test_extended_mpfr(dtype, device):
    bits = np.finfo(dtype).bits
    failures = []
    for name, op, inputs, expected in real_cases(dtype, 1024):
        got = op(*inputs, device=device)
        # Platform math functions have sample limits distinct from the
        # adaptive-rounding contract of the original real kernels.
        worst = max(ulps(float(a), b, bits) for a, b in zip(got, expected))
        print(bits, name, worst)
        limit = {"hypot": 2, "fma": 0}.get(name, 3)
        if worst > limit:
            failures.append((name, worst, limit))
    assert not failures, failures


@pytest.mark.parametrize("dtype,device", COMPLEX_CASES)
def test_complex_mpc(dtype, device):
    eps = np.finfo(dtype).eps
    for name, op, inputs, expected in complex_cases(dtype, 128):
        np.testing.assert_allclose(op(*inputs, device=device), expected, rtol=16*eps, atol=4*eps, err_msg=name)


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
