"""Mask bytes, immediate results, typed evaluation and output ownership."""

import inspect
import pickle
import weakref

import numpy as np
import pytest

from radix import arithmetic as ar, complex as cx, core, elementary as el, tensor


def test_named_parameters():
    assert str(inspect.signature(ar.where)) == "(condition, x, y, *, out=None, device=None)"
    assert str(inspect.signature(ar.greater)) == "(x, y, *, out=None, device=None)"
    assert str(inspect.signature(el.ldexp)) == "(x, exponent, *, out=None, device=None)"
    assert el.scalbn.__name__ == "scalbn"
    assert ar.where(condition=True, x=2., y=3.) == 2.
    assert ar.isfinite(x=1.) is True
    assert el.ldexp(x=2., exponent=3) == el.scalbn(x=2., exponent=3) == 16.
    for fn in (ar.signbit, ar.less, ar.where, el.ldexp, el.sin):
        assert fn.__doc__ and pickle.loads(pickle.dumps(fn)) is fn


def test_scalar_masks_and_promotion():
    assert ar.isfinite(-1.) is True
    assert ar.signbit(-0.) is True
    assert ar.signbit(np.float32(-0.)) is True
    assert ar.less(-1, 0.) is True
    assert ar.equal(2**53, 2**53 + 1) is True  # comparisons use the real dtype
    assert ar.logical_xor(False, True) is True
    assert ar.logical_not(True) is False
    assert ar.where(True, True, False) is True
    mixed = ar.where(True, True, 2)
    assert type(mixed) is float and mixed == 1.
    assert np.signbit(ar.where(False, 1., -0.))
    with pytest.raises(TypeError):
        ar.logical_and(True, 1)
    with pytest.raises(TypeError):
        ar.equal(1 << 64, 1)
    with pytest.raises(OverflowError):
        ar.equal(1 << 1024, 1)

    x = tensor.lazy(np.arange(3.))
    assert weakref.ref(x)() is x
    result = ar.where(ar.less(x, 1.), -1., 1.)
    assert isinstance(result, tensor.Expression)
    np.testing.assert_array_equal(result.eval(), [-1., 1., 1.])


@pytest.mark.parametrize("scale", [el.ldexp, el.scalbn])
def test_scale_scalar_precision_and_integer_range(scale):
    for integer in (int, np.int32, np.int64):
        assert scale(-1., integer(-1)) == -.5
        assert scale(-1., integer(-150)) == -(2. ** -150)
        half = scale(np.float32(-1), integer(-150))
        assert type(half) is float and half == 0. and np.signbit(half)
    assert scale(1., 2**63 - 1) == np.inf
    assert scale(1., -(2**63)) == 0.
    with pytest.raises(TypeError):
        scale(1., True)
    with pytest.raises(TypeError):
        scale(1., 1 << 64)


@pytest.mark.parametrize("simd", ["auto", "avx2", "scalar"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_comparison_paths(simd, dtype):
    info = np.finfo(dtype)
    raw = np.array([0., -0., 1., -1., np.inf, -np.inf, np.nan, -np.nan,
                    info.tiny, -info.smallest_subnormal, info.max], dtype)
    a, b = np.meshgrid(raw, raw)
    a = np.tile(a, (9, 10))
    b = np.tile(b, (9, 10))
    with core.execution(simd=simd):
        for op in ("isfinite", "isnan", "isinf", "signbit", "equal", "not_equal",
                   "less", "less_equal", "greater", "greater_equal"):
            call, ref = getattr(ar, op), getattr(np, op)
            cases = [(a,)] if ref.nin == 1 else [(a, b), (a, dtype(0)), (dtype(2), b)]
            for args in cases:
                expected = ref(*args)
                dst = np.empty_like(expected)
                output = call(*args)
                assert output.dtype == bool and output.flags.c_contiguous
                assert output.ctypes.data % core.alignment == 0
                np.testing.assert_equal(output.view("u1"), expected.astype("u1"))
                assert call(*args, out=dst) is dst
                np.testing.assert_equal(dst, expected)
                np.testing.assert_equal(call(*args, device="cpu"), expected)
                strided = [v[::-1, ::-1] if isinstance(v, np.ndarray) else v for v in args]
                np.testing.assert_equal(call(*strided), expected[::-1, ::-1])
    assert ar.signbit(np.asarray(-0., dtype)) is True
    assert ar.isfinite(np.empty((3, 0), dtype)).shape == (3, 0)


@pytest.mark.parametrize("simd", ["auto", "avx2", "scalar"])
@pytest.mark.parametrize("n", [0, 1, 4, 7, 8, 31, 32, 33, 63, 65, 2051, 8199, 16417])
def test_boolean_storage(n, simd):
    with core.execution(simd=simd):
        check_mask_bytes(n)


def check_mask_bytes(n):
    raw = np.resize(np.array([0, 2, 255, 17, 0, 128, 0, 1], "u1"), n)
    a, b = raw.view(bool), np.roll(raw, 2).view(bool)
    yes, no = raw != 0, np.roll(raw, 2) != 0
    for op in ("logical_and", "logical_or", "logical_xor", "logical_not"):
        call, ref = getattr(ar, op), getattr(np, op)
        args = (a,) if ref.nin == 1 else (a, b)
        expected = ref(yes) if ref.nin == 1 else ref(yes, no)
        result = call(*args)
        np.testing.assert_equal(result.view("u1"), expected.astype("u1"))
        alias = raw.copy().view(bool)
        assert call(alias, *args[1:], out=alias) is alias
        np.testing.assert_equal(alias.view("u1"), expected.astype("u1"))
        if ref.nin == 2:
            right = b.view("u1").copy().view(bool)
            assert call(a, right, out=right) is right
            np.testing.assert_equal(right.view("u1"), expected.astype("u1"))
    for dtype in (np.float32, np.float64):
        x = np.arange(n, dtype=dtype)
        y = -x
        expect = np.where(yes, x, y)
        np.testing.assert_equal(ar.where(a, x, dtype(-1)), np.where(yes, x, dtype(-1)))
        np.testing.assert_equal(ar.where(a, dtype(1), dtype(-1)), np.where(yes, 1, -1))
        assert ar.where(a, x, y, out=y) is y
        np.testing.assert_equal(y, expect)
        np.testing.assert_equal(np.signbit(y), np.signbit(expect))


def test_shared_output_and_program_components():
    a = np.arange(66, dtype="f8") - 30
    m = np.empty(a.size * 2, dtype=bool)
    assert ar.greater(a, 0., out=m[::2]) is not None
    np.testing.assert_equal(m[::2], a > 0)
    t = tensor.lazy(a)
    cond = ar.isfinite(t) & (t < 0)
    expected = np.where(a < 0, a, -a)
    np.testing.assert_equal(tensor.plan(ar.where(cond, t, -t))(), expected)
    z = np.array([complex(2., -0.), complex(-3., 4.), complex(np.inf, np.nan)])
    for name in ("isfinite", "isinf", "isnan", "equal", "not_equal"):
        args = (z,) if getattr(np, name).nin == 1 else (z, z)
        np.testing.assert_equal(getattr(ar, name)(*args), getattr(np, name)(*args))
    for call, ref in ((cx.real, np.real), (cx.imag, np.imag), (cx.abs, np.abs), (cx.angle, np.angle)):
        np.testing.assert_allclose(call(z), ref(z))
