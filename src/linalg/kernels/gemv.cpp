#include "inner.hpp"

namespace radix::linalg::detail::simd {

template<Real T>
void gemv256(MatrixView<T> a, VectorView<T> x, T* out, std::size_t first, std::size_t last, double peak) {
    rows(a, x, out, first, last, peak);
}

template<Real T>
Accumulator<double> norm256(VectorView<T> x, double peak) noexcept {
    return fast_squares(x, peak);
}

template void gemv256(MatrixView<float>, VectorView<float>, float*, std::size_t, std::size_t, double);
template void gemv256(MatrixView<double>, VectorView<double>, double*, std::size_t, std::size_t, double);
template Accumulator<double> norm256(VectorView<float>, double) noexcept;
template Accumulator<double> norm256(VectorView<double>, double) noexcept;

}  // namespace radix::linalg::detail::simd
