#define RADIX_SIMD_512
#include "inner.hpp"
#include "transposed.hpp"

namespace radix::linalg::detail::simd {

template <Real T>
void transposed512(MatrixView<T> a, VectorView<T> x, T* out, std::size_t first, std::size_t last,
                   double measure) {
    transposed(a, x, out, first, last, measure);
}

template void transposed512(MatrixView<float>, VectorView<float>, float*, std::size_t, std::size_t, double);
template void transposed512(MatrixView<double>, VectorView<double>, double*, std::size_t, std::size_t,
                            double);

template <Real T>
void gemv512(MatrixView<T> a, VectorView<T> x, T* out, std::size_t first, std::size_t last, double measure) {
    rows(a, x, out, first, last, measure);
}

template void gemv512(MatrixView<float>, VectorView<float>, float*, std::size_t, std::size_t, double);
template void gemv512(MatrixView<double>, VectorView<double>, double*, std::size_t, std::size_t, double);

} // namespace radix::linalg::detail::simd
