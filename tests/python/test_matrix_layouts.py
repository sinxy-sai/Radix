"""Matrix packing must preserve logical strides, scalar replays and destination ownership."""

import numpy as np
import pytest

from radix import core, linalg as la


def check_product(a, b):
    expected = la.matmul(np.ascontiguousarray(a), np.ascontiguousarray(b))
    actual = la.matmul(a, b)
    np.testing.assert_array_equal(actual, expected)
    zeros = expected == 0
    np.testing.assert_array_equal(np.signbit(actual[zeros]), np.signbit(expected[zeros]))
    for i, j in ((0, 0), (a.shape[0] - 1, b.shape[1] - 1), (a.shape[0] // 2, b.shape[1] // 2)):
        ref = la.dot(a[i], b[:, j])
        assert actual[i, j] == ref or (np.isnan(ref) and np.isnan(actual[i, j]))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("simd", ["auto", "avx2"])
@pytest.mark.parametrize("shape", [(4, 4, 4), (7, 9, 15), (8, 16, 16), (13, 127, 17),
                                   (31, 129, 33), (97, 131, 99), (33, 513, 67)])
def test_matrix_panels(dtype, simd, shape):
    m, k, n = shape
    rng = np.random.default_rng(271 * m + k)
    # NaN padding catches reads across either the short row or final column.
    a = np.full((k, m + 3), np.nan, dtype=dtype).T[1:m+1]
    b = np.full((n, k + 3), np.nan, dtype=dtype).T[1:k+1]
    a[:] = rng.normal(size=a.shape)
    b[:] = rng.normal(size=b.shape)
    with core.execution(simd=simd):
        check_product(a, b)
        check_product(a[:, ::-1], b[:, ::-1])
        check_product(a[::-1], b[::-1])
        check_product(a[::2, ::-1], b[::-1, 1::2])
        # Force the final cell down to the scalar product replay.
        a[-1] = 1
        b[:, -1] = 0
        info = np.finfo(dtype)
        b[[0, 1, -1], -1] = [1., info.eps / 2, info.smallest_subnormal]
        check_product(a, b)
        b[-1, -1] = np.nan
        check_product(a, b)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_gram_layout_and_alias(dtype):
    rng = np.random.default_rng(77)
    raw = rng.normal(size=(103, 141)).astype(dtype)
    for a in (raw, raw.T, raw[::-1, ::-2], raw[:, ::-1].T):
        with core.execution(threads=4):
            check_product(a, a.T)
    # Same origin, different strides. Mirroring would give a wrong result.
    x = raw[:65, :65]
    y = raw[:65, :130:2]
    check_product(x, y.T)
    square = raw[:, :103]
    original = square.copy()
    expected = la.matmul(original, original.T)
    with pytest.raises(core.ShapeError, match="overlapping"):
        la.matmul(square, square.T, out=square)
    np.testing.assert_array_equal(square, original)
    assert la.matmul(square, original.T, out=square) is square
    np.testing.assert_array_equal(square, expected)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_large_transposed_input(dtype):
    # More than 4 MiB on the transposed side, but only 5 x 129 outputs.
    rng = np.random.default_rng(225)
    a = rng.normal(size=(5, 8193)).astype(dtype)
    b = rng.normal(size=(129, 8193)).astype(dtype)
    check_product(a, b.T)
    check_product(b.T.copy().T, a.T)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("shape", [(17, 29, 31), (41, 23, 19)])
def test_strided_selection(dtype, shape):
    m, k, n = shape
    rng = np.random.default_rng(5463)
    select = np.zeros((k, m), dtype=dtype).T
    indices = np.arange(m - 1) % (k // 2)
    select[np.arange(m - 1), indices] = rng.normal(size=m - 1)
    values = rng.normal(size=(n, k)).astype(dtype).T
    select[0, 0], values[0, 0] = -.5, np.finfo(dtype).smallest_subnormal
    for x, y in ((select, values), (select[::-1, ::-1], values[::-1]),
                 (select[::2], values[:, ::-2])):
        check_product(x, y)
        check_product(y.T, x.T)
    # A nonfinite operand times an unselected row is still observable.
    values[-1, -1] = np.inf
    check_product(select, values)
    assert np.isnan(la.matmul(select, values)[:, -1]).all()


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("shape", [(1, 32, 1), (2, 15, 4), (4, 255, 65), (17, 258, 3),
                                   (8, 257, 31), (65, 67, 8), (13, 16384, 2)])
def test_narrow_product(dtype, shape):
    m, k, n = shape
    rng = np.random.default_rng(341 * m + k)
    a = rng.normal(size=(k, m+3)).astype(dtype).T[:m]
    b = rng.normal(size=(n, k+3)).astype(dtype).T[:k]
    for x, y in ((a, b), (a.copy(), b), (a, b.copy()), (a.copy(), b[::-1]), (a[:, ::-1], b)):
        check_product(x, y)
    v = rng.normal(size=2*k).astype(dtype)[::-2]
    np.testing.assert_array_equal(la.matvec(a, v), la.matvec(a.copy(), v.copy()))
    np.testing.assert_array_equal(la.vecmat(v, b), la.vecmat(v.copy(), b.copy()))
    # An invalid measure late in a group must still replace all provisional output.
    a[-1, -1] = np.inf
    b[:, -1] = 0
    check_product(a, b.copy())
    check_product(a.copy(), b)
