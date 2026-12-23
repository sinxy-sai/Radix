"""Run from a Python environment with radix-math installed."""

import numpy as np

from radix import __version__, core, elementary, linalg, signal


def main():
    print(f"Radix {__version__}")
    data = core.zeros(3, np.float32)
    data[:] = [1, 4, 9]
    print("aligned       ", data.ctypes.data % core.alignment == 0)
    print("precision     ", core.finfo(data.dtype).digits)
    print("pi (float32)  ", core.constants(data.dtype).pi)
    print("sqrt(2)       ", elementary.sqrt(2))
    print("sqrt(float32) ", elementary.sqrt(data))
    x, ones = [1e16, 1, -1e16], [1, 1, 1]
    print("sum           ", linalg.sum(x))
    print("dot           ", linalg.dot(x, ones))
    print("matmul        ", linalg.matmul([x], [[1], [1], [1]])[0, 0])
    print("correlation   ", signal.correlate2d([x], [ones])[0, 1])
    print("norm          ", linalg.norm([3, 4]))

    image = [[110, 165, 165], [110, 110, 175], [110, 110, 110]]
    edges = [[0, -1, 0], [-1, 4, -1], [0, -1, 0]]
    print("edge response ", signal.correlate2d(image, edges)[1, 1])
    spectrum = signal.fft([1, 2, 3, 4])
    print("fft           ", spectrum)
    print("ifft (real)   ", signal.ifft(spectrum).real)


if __name__ == "__main__":
    main()
