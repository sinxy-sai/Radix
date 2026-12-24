"""Run from a Python environment with radix-math installed."""

import numpy as np

from radix import __version__, arithmetic, core, elementary, linalg


def main():
    print(f"Radix {__version__}")
    print("backend      ", core.backend)
    n = arithmetic.BigInt("18446744073709551616")
    print("integer      ", n + 1)
    gain = arithmetic.FixedPoint.from_ratio(3, 2)
    print("fixed point  ", float(gain * arithmetic.FixedPoint(-2)))
    data = core.zeros((2, 3), np.float32)
    data[:] = [[1, 4, 9], [16, 25, 36]]
    print("aligned      ", data.ctypes.data % core.alignment == 0)
    print("precision    ", core.finfo(data.dtype).digits)
    roots = elementary.sqrt(data)
    print("roots        ", roots)
    print("broadcast    ", arithmetic.add(roots, np.array([1, 2, 3], np.float32)))
    print("round        ", arithmetic.round([-1.5, -0.5, 0.5, 1.5]))
    print("remainder    ", arithmetic.fmod(-7, 3))
    print("pow          ", elementary.pow([-2, 2, 3], 3))
    print("log2         ", elementary.log2([0.5, 1, 2, 4]))
    print("near zero    ", elementary.expm1(elementary.log1p(1e-20)))
    print("sin(pi/2)    ", elementary.sin(core.constants().pi / 2))
    print("atan2        ", elementary.atan2(1, -1))
    print("norm         ", linalg.norm([3, 4]))
    print("matvec       ", linalg.matvec(roots, [1, 0, -1]))
    print("matmul       ", linalg.matmul(roots, roots.T))


if __name__ == "__main__":
    main()
