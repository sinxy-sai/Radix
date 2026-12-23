#pragma once

#include <radix/core/types.hpp>

#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

namespace radix {
namespace detail {

inline std::size_t matrix_size(std::size_t rows, std::size_t cols) {
    if (cols && rows > std::numeric_limits<std::size_t>::max() / cols)
        throw std::length_error("matrix size overflow");
    return rows * cols;
}

}  // namespace detail

// Read-only view. The backing storage must outlive the view. Stride is in elements.
template<Real T>
class MatrixView {
public:
    MatrixView(VectorView<T> values, std::size_t rows, std::size_t cols)
        : values_(values), rows_(rows), cols_(cols), stride_(cols) {
        if (values.size() != detail::matrix_size(rows, cols))
            throw std::invalid_argument("matrix shape does not match storage size");
    }

    MatrixView(VectorView<T> values, std::size_t rows, std::size_t cols, std::size_t stride)
        : values_(values), rows_(rows), cols_(cols), stride_(stride) {
        if (stride < cols) throw std::invalid_argument("row stride is smaller than row width");
        // Use division to avoid overflow in (rows - 1) * stride + cols.
        if (rows && cols && (values.size() < cols || rows - 1 > (values.size() - cols) / stride))
            throw std::invalid_argument("strided matrix exceeds storage");
    }

    [[nodiscard]] std::size_t rows() const noexcept { return rows_; }
    [[nodiscard]] std::size_t cols() const noexcept { return cols_; }
    [[nodiscard]] std::size_t row_stride() const noexcept { return stride_; }
    [[nodiscard]] T operator()(std::size_t row, std::size_t col) const noexcept {
        return values_[row * stride_ + col];
    }

private:
    VectorView<T> values_;
    std::size_t rows_, cols_, stride_;
};

// Owning, zero-initialized row-major matrix. Element access is unchecked.
template<Real T>
class Matrix {
public:
    Matrix(std::size_t rows, std::size_t cols)
        : values_(detail::matrix_size(rows, cols)), rows_(rows), cols_(cols) {}

    [[nodiscard]] std::size_t rows() const noexcept { return rows_; }
    [[nodiscard]] std::size_t cols() const noexcept { return cols_; }
    [[nodiscard]] MatrixView<T> view() const & { return {values_, rows_, cols_}; }
    MatrixView<T> view() const && = delete;
    [[nodiscard]] T* data() noexcept { return values_.data(); }
    [[nodiscard]] const T* data() const noexcept { return values_.data(); }
    T& operator()(std::size_t row, std::size_t col) noexcept {
        return values_[row * cols_ + col];
    }
    T operator()(std::size_t row, std::size_t col) const noexcept {
        return values_[row * cols_ + col];
    }

private:
    std::vector<T> values_;
    std::size_t rows_, cols_;
};

}  // namespace radix
