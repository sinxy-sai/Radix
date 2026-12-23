#pragma once

#include <radix/core/matrix.hpp>

namespace radix::signal {

// Odd kernel, no flipping, nearest-edge replication, same output shape.
template<Real T>
[[nodiscard]] Matrix<T> correlate2d(MatrixView<T> image, MatrixView<T> kernel);

// Positive power-of-two lengths. Forward exponent is negative. Inverse scales by 1/N.
template<Real T>
[[nodiscard]] Buffer<Complex<T>> fft(VectorView<Complex<T>> x);
template<Real T>
[[nodiscard]] Buffer<Complex<T>> ifft(VectorView<Complex<T>> x);

}  // namespace radix::signal
