#pragma once

#include "core/numeric/accumulator.hpp"
#include <radix/core/matrix.hpp>
#include <optional>

namespace radix::linalg::detail {
using numeric::Accumulator;
using numeric::products;

// A nonzero product can round to -0. Only add +0 when a factor
// is exactly zero, including invalid products such as 0*inf.
template <Real T> T one_product(T x, T y) noexcept {
    const T p = x * y;
    return x == 0 || y == 0 ? T{} + p : p;
}

enum class VectorOp { sum, mean, dot };

inline constexpr std::size_t rows_per_tile = 16;
inline constexpr std::size_t cols_per_tile = 16;

#ifdef RADIX_HAS_FMA
namespace simd {
inline constexpr std::size_t strip_width = 1024;
inline constexpr std::size_t wide_strip = 4096;
inline constexpr std::size_t single_block = 8192;
inline constexpr std::size_t norm_block = 4096;
float refine_dot(VectorView<float>, VectorView<float>);
double short_dot(VectorView<double>, VectorView<double>);
float norm_block256(VectorView<float>) noexcept;
std::optional<double> norm_block256(VectorView<double>) noexcept;
template <Real T> std::optional<Accumulator<T>> grid_sum(VectorView<T>) noexcept;
template <VectorOp Op> float direct256(VectorView<float>, VectorView<float>);

template <Real T> void transposed256(MatrixView<T>, VectorView<T>, T*, std::size_t, std::size_t, double);
template <Real T> void gemv256(MatrixView<T>, VectorView<T>, T*, std::size_t, std::size_t, double);
template <Real T> Accumulator<double> norm256(VectorView<T>, double) noexcept;
#ifdef RADIX_HAS_AVX512
inline constexpr std::size_t double_block = 4096;
float norm_block512(VectorView<float>) noexcept;
std::optional<double> norm_block512(VectorView<double>) noexcept;
template <VectorOp Op> double direct512(VectorView<double>, VectorView<double>);
template <bool Dot> Accumulator<double> reduce512(VectorView<double>, VectorView<double>) noexcept;
template <Real T> void transposed512(MatrixView<T>, VectorView<T>, T*, std::size_t, std::size_t, double);
template <Real T> void gemv512(MatrixView<T>, VectorView<T>, T*, std::size_t, std::size_t, double);
template <Real T> Accumulator<double> norm512(VectorView<T>, double) noexcept;
#endif

template <Real T> Accumulator<T> sum(VectorView<T> x) noexcept;
template <Real T> Accumulator<T> dot(VectorView<T> x, VectorView<T> y) noexcept;
template <Real T> double maximum(VectorView<T> x) noexcept;
template <Real T> Accumulator<double> squares(VectorView<T> x, double factor) noexcept;

// False requests scalar evaluation of this tile (unsafe product exponents).
template <Real T>
bool tile(MatrixView<T> a, MatrixView<T> b, std::span<T> result, std::size_t row, std::size_t col,
          std::size_t rows, std::size_t cols);

} // namespace simd
#endif

} // namespace radix::linalg::detail
