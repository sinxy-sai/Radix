#define RADIX_SIMD_512
#include "registers.hpp"
#include "inner.hpp"

namespace radix::linalg::detail::simd {

void single512(const Block& p) noexcept { panel_kernel<false>(p); }
void grid512(const Block& p) noexcept { panel_kernel<false, false, true>(p); }
void double512(const Block& p) noexcept {
    if (p.depth % 2 == 0) panel_kernel<true, true>(p);
    else panel_kernel<true>(p);
}
void paired512(const Block& p) noexcept { paired_kernel(p); }

template<Real T>
void gemv512(MatrixView<T> a, VectorView<T> x, T* out, std::size_t first, std::size_t last, double peak) {
    rows(a, x, out, first, last, peak);
}

template<Real T>
Accumulator<double> norm512(VectorView<T> x, double peak) noexcept {
    if constexpr (std::same_as<T, double>) {
        if (peak == 0.) return fast_squares<T, true>(x, 16.);
    }
    return fast_squares(x, peak);
}

template void gemv512(MatrixView<float>, VectorView<float>, float*, std::size_t, std::size_t, double);
template void gemv512(MatrixView<double>, VectorView<double>, double*, std::size_t, std::size_t, double);
template Accumulator<double> norm512(VectorView<float>, double) noexcept;
template Accumulator<double> norm512(VectorView<double>, double) noexcept;

}  // namespace radix::linalg::detail::simd
