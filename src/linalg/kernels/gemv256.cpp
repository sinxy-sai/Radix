#include "inner.hpp"
#include "transposed.hpp"

namespace radix::linalg::detail::simd {

template <Real T>
void transposed256(MatrixView<T> a, VectorView<T> x, T* out, std::size_t first, std::size_t last,
                   double measure) {
    transposed(a, x, out, first, last, measure);
}

template void transposed256(MatrixView<float>, VectorView<float>, float*, std::size_t, std::size_t, double);
template void transposed256(MatrixView<double>, VectorView<double>, double*, std::size_t, std::size_t,
                            double);

template <Real T>
void gemv256(MatrixView<T> a, VectorView<T> x, T* out, std::size_t first, std::size_t last, double measure) {
    rows(a, x, out, first, last, measure);
}

float norm_block256(VectorView<float> x) noexcept {
    return float_norm(x);
}

std::optional<double> norm_block256(VectorView<double> x) noexcept {
    return numeric::rounded_root<double, true>(double_squares(x, 0.), x.size());
}

template <Real T> Accumulator<double> norm256(VectorView<T> x, double peak) noexcept {
    return fast_squares(x, peak);
}

template void gemv256(MatrixView<float>, VectorView<float>, float*, std::size_t, std::size_t, double);
template void gemv256(MatrixView<double>, VectorView<double>, double*, std::size_t, std::size_t, double);
template Accumulator<double> norm256(VectorView<float>, double) noexcept;
template Accumulator<double> norm256(VectorView<double>, double) noexcept;

} // namespace radix::linalg::detail::simd
