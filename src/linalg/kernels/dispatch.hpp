#pragma once

#include "../reduction.hpp"
#include <radix/core/matrix.hpp>

namespace radix::linalg::detail {

inline constexpr std::size_t rows_per_tile = 16;
inline constexpr std::size_t cols_per_tile = 16;

#ifdef RADIX_HAS_FMA
namespace simd {

template<Real T> Accumulator<T> sum(VectorView<T> x) noexcept;
template<Real T> Accumulator<T> dot(VectorView<T> x, VectorView<T> y) noexcept;
template<Real T> double maximum(VectorView<T> x) noexcept;
template<Real T> Accumulator<double> squares(VectorView<T> x, double factor) noexcept;

template<Real T>
bool gemm(MatrixView<T> a, MatrixView<T> b, Matrix<T>& result);

// False requests scalar evaluation of this tile (unsafe product exponents).
template<Real T>
bool tile(MatrixView<T> a, MatrixView<T> b, Matrix<T>& result, std::size_t row,
          std::size_t col, std::size_t rows, std::size_t cols);

}  // namespace simd
#endif

}  // namespace radix::linalg::detail
