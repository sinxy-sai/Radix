"""Shared elementwise output and dispatch contracts."""

import os

import numpy as np
import pytest

from radix import arithmetic as ar, core, elementary as el
from radix._expression import OPS


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_reuse_and_exact_alias(dtype):
    for n in (0, 1, 2, 3, 4, 5, 7, 8, 9, 16, 31, 32, 33, 67):
        a = np.linspace(-1.125, 1.125, n, dtype=dtype)
        a[::7] = -0.
        b = np.full_like(a, 0.5)
        out = np.empty_like(a)
        for module in (ar, el):
            for name in module.__all__:
                if name not in OPS or OPS[name][2] != "value":
                    continue
                fn = getattr(module, name)
                extra = (b, b + 1)[:OPS[name][0] - 1]
                expected = fn(a, *extra)
                assert fn(a, *extra, out=out) is out
                np.testing.assert_array_equal(out, expected)
                x = a.copy()
                assert fn(x, *extra, out=x) is x
                np.testing.assert_array_equal(x, expected)
                for values in (out, x):
                    mask = expected == 0
                    np.testing.assert_array_equal(np.signbit(values[mask]), np.signbit(expected[mask]))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_multiply_add(dtype):
    x = np.arange(1, 91, dtype=dtype).reshape(10, 9)
    z = x[0].copy()
    for y in (dtype(-0.5), x[:, :1], x[::1, ::-1]):
        expected = ar.add(ar.multiply(x, y), z)
        out = np.empty_like(x)
        assert ar.multiply_add(x, y, z, out=out) is out
        np.testing.assert_array_equal(out, expected)
        np.testing.assert_array_equal(ar.multiply_add(x, y, z), expected)
    eps = np.finfo(dtype).eps
    x = np.full(65, 1+eps, dtype=dtype)
    ar.multiply_add(x, dtype(1-eps), dtype(-1), out=x)
    np.testing.assert_array_equal(x, 0)
    assert ar.multiply_add(2, 3, 4) == 10.
    assert ar.multiply_add(np.empty((0, 3)), 1, 2).shape == (0, 3)
    assert ar.multiply_add(1, [[2]], [3]).shape == (1, 1)
    with pytest.raises(core.ShapeError):
        ar.multiply_add([1, 2], [1, 2, 3], 0)


def test_out_shapes_and_overlap():
    a = np.arange(6.).reshape(2, 3)
    out = np.empty_like(a)
    assert ar.add(a[:, :1], a[0], out=out) is out
    np.testing.assert_array_equal(out, a)
    assert el.atan2(a, 2., out=out) is out
    ar.add(1., a, out=a)
    np.testing.assert_array_equal(a, np.arange(1., 7.).reshape(2, 3))
    assert el.exp(0., out=np.empty(())) == 1.
    with pytest.raises(core.ShapeError):
        el.exp(a, out=out.ravel())
    with pytest.raises(TypeError):
        el.exp(a, out=out.astype(np.float32))
    reversed_out = out[:, ::-1]
    assert el.exp(a, out=reversed_out) is reversed_out
    np.testing.assert_array_equal(reversed_out, el.exp(a))
    out.flags.writeable = False
    with pytest.raises(ValueError):
        el.exp(a, out=out)
    flat = a.ravel()
    before = flat.copy()
    with pytest.raises(core.ShapeError):
        el.exp(flat[1:], out=flat[:-1])
    with pytest.raises(core.ShapeError):
        ar.add(flat, flat[:1], out=flat)
    with pytest.raises(core.ShapeError):
        ar.multiply_add(flat, 2., flat[:1], out=flat)
    np.testing.assert_array_equal(flat, before)


def test_kernel_query():
    assert core.cpu_profile in ("generic", "amd_19h_74h")
    assert core.kernel_for("sin", np.float32, 1) == "scalar"
    for op in ("add", "minimum", "multiply_add", "clip", "fma", "pow", "atan2",
               "fmod", "ieee_remainder", "divmod", "floor_divide", "remainder"):
        for dtype in (np.float32, np.float64):
            assert core.kernel_for(op, dtype, 4096, broadcast=True) == core.kernel_for(op, dtype, 4096)
    assert core.kernel_for("where", np.float64, 4096, broadcast=True) != "avx512"
    if core.fma_enabled:
        assert core.kernel_for("log", np.float32, 2) == "short_fma"
        assert core.kernel_for("log", np.float64, 2) == "scalar"
    expected = "avx2_fma" if core.backend == "avx2" and core.fma_enabled else core.backend
    if core.backend in ("sve", "neon"):
        assert core.kernel_for("add", np.float32, 4096) == core.backend
        expected = "scalar"
    assert core.kernel_for("sin", np.float32, 4096) == expected
    for op in ("fmod", "ieee_remainder", "divmod", "floor_divide", "remainder"):
        for dtype in (np.float32, np.float64):
            assert core.kernel_for(op, dtype, 4096) == (expected if core.fma_enabled else "scalar")
    if core.backend == "avx512" and core.cpu_profile == "amd_19h_74h":
        assert core.kernel_for("abs", np.float32, 4096) == "avx2"
        assert core.kernel_for("add", np.float32, 4096) == "avx512"
    if os.getenv("RADIX_DISABLE_SIMD") == "1":
        assert core.backend == "scalar"
    if os.getenv("RADIX_DISABLE_AVX512") == "1":
        assert core.backend != "avx512"
    with pytest.raises(ValueError):
        core.kernel_for("unknown", float, 2)
    with pytest.raises(TypeError):
        core.kernel_for("log", np.int32, 9)
    with pytest.raises(ValueError):
        core.kernel_for("log", np.float64, -1)
