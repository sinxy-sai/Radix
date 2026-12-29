#pragma once

#include <radix/core/array.hpp>
#include <radix/core/matrix.hpp>
#include <utility>

namespace radix::linalg::detail {

// Input geometry for packing and scalar replays. The caller has already
// checked the ranks, storage bounds, dimensions and output disjointness.
template <Real T> struct Operand {
    const T* origin;
    std::size_t height, width;
    std::ptrdiff_t row_step, col_step;

    Operand(MatrixView<T> x) noexcept
        : origin(x.storage().data()), height(x.rows()), width(x.cols()),
          row_step(static_cast<std::ptrdiff_t>(x.row_stride())), col_step(1) {}
    Operand(const ArrayView<const T>& x) noexcept
        : origin(x.data()), height(x.shape()[0]), width(x.shape()[1]), row_step(x.strides()[0]),
          col_step(x.strides()[1]) {}

    Operand transpose() const noexcept {
        auto x = *this;
        std::swap(x.height, x.width);
        std::swap(x.row_step, x.col_step);
        return x;
    }
    std::size_t rows() const noexcept { return height; }
    std::size_t cols() const noexcept { return width; }
    bool contiguous_rows() const noexcept {
        return col_step == 1 && row_step >= static_cast<std::ptrdiff_t>(width);
    }
    const T* at(std::size_t i, std::size_t j = 0) const noexcept {
        return origin + static_cast<std::ptrdiff_t>(i) * row_step + static_cast<std::ptrdiff_t>(j) * col_step;
    }
    T operator()(std::size_t i, std::size_t j) const noexcept { return *at(i, j); }
    std::size_t row_stride() const noexcept { return static_cast<std::size_t>(row_step); }
};

template <Real T> bool narrow(const Operand<T>& a, const Operand<T>& b, std::span<T> out);
namespace simd {
#ifdef RADIX_HAS_AVX512
template <Real T> bool direct512(const Operand<T>& a, const Operand<T>& b, T* out, bool symmetric);
#endif
template <Real T> bool gemm(const Operand<T>& a, const Operand<T>& b, std::span<T> out);
} // namespace simd

} // namespace radix::linalg::detail
