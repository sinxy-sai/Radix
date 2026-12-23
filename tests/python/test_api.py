import gc
from importlib.metadata import version

import numpy as np
import pytest

import radix
from radix import elementary, linalg, signal


def test_public_api():
    assert version("radix-math") == radix.__version__ == "0.2.0"
    assert not hasattr(radix, "sqrt")
    assert not hasattr(radix, "dot")
    assert not hasattr(radix, "fft")
    assert elementary.sqrt([1, 4]).dtype == np.float64
    with pytest.raises(TypeError):
        elementary.sqrt(1j)


def test_outputs_own_their_native_storage():
    col = linalg.matmul([[1, 2], [3, 4]], [[5], [6]])[:, 0]
    part = signal.fft([1, 2, 3, 4])[1:]
    gc.collect()
    np.testing.assert_array_equal(col, [17, 39])
    np.testing.assert_allclose(part, [-2 + 2j, -2, -2 - 2j])
    col[1] = 5
    assert col[1] == 5


@pytest.mark.parametrize("fn,args,error", [
    (linalg.dot, ([1], [2, 3]), ValueError),
    (linalg.norm, ([[1]],), ValueError),
    (linalg.sum, ([1j],), TypeError),
    (linalg.sum, (["3", "4"],), TypeError),
    (linalg.matmul, ([1], [1]), ValueError),
    (linalg.matmul, ([[1, 2]], [[3]]), ValueError),
    (signal.correlate2d, ([[1]], [[1, 2]]), ValueError),
    (signal.correlate2d, ([[1]], np.empty((0, 3))), ValueError),
    (signal.fft, ([],), ValueError),
    (signal.fft, ([1, 2, 3],), ValueError),
    (signal.ifft, (np.zeros((2, 2)),), ValueError),
    (signal.ifft, (np.zeros(6),), ValueError),
])
def test_invalid_input(fn, args, error):
    with pytest.raises(error):
        fn(*args)
