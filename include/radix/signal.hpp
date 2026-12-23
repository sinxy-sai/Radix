#pragma once

#include <radix/core/matrix.hpp>

namespace radix::signal {

// Odd kernel, no flipping, nearest-edge replication, same output shape.
template<Real T>
[[nodiscard]] Matrix<T> correlate2d(MatrixView<T> image, MatrixView<T> kernel);

// Positive power-of-two lengths. Forward exponent is negative. Inverse scales by 1/N.
template<Real T>
[[nodiscard]] std::vector<Complex<T>> fft(std::span<const Complex<T>> x);
template<Real T>
[[nodiscard]] std::vector<Complex<T>> ifft(std::span<const Complex<T>> x);

}  // namespace radix::signal
