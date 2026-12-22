"""Run with the Python interpreter that has radix-math installed."""

import radix


def main():
    print(f"Radix {radix.__version__}")
    print("sqrt(2)      ", radix.sqrt(2))
    print("sum          ", radix.sum([1e16, 1, -1e16]))
    print("dot          ", radix.dot([1, 2, 3], [4, 5, 6]))
    print("norm         ", radix.norm([3, 4]))
    print("matmul\n", radix.matmul([[1, 2], [3, 4]], [[5], [6]]))

    # The 3x3 neighborhood from the pixel demo. Keep signed responses.
    image = [[110, 165, 165], [110, 110, 175], [110, 110, 110]]
    edges = [[0, -1, 0], [-1, 4, -1], [0, -1, 0]]
    print("edge response", radix.correlate2d(image, edges)[1, 1])

    spectrum = radix.fft([1, 2, 3, 4])
    print("fft          ", spectrum)
    print("ifft (real)  ", radix.ifft(spectrum).real)


if __name__ == "__main__":
    main()
