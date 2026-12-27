#pragma once

#include <radix/core/buffer.hpp>

#include <cstddef>
#include <utility>

namespace radix {

namespace memory::detail {
struct MatrixAccess;
}

// Read-only view. The backing storage must outlive the view. Stride is in elements.
template<Scalar T>
class MatrixView {
public:
    MatrixView(VectorView<T> values, std::size_t rows, std::size_t cols)
        : values_(values), rows_(rows), cols_(cols), stride_(cols) {
        if (values.size() != memory::checked_product(rows, cols))
            throw ShapeError("matrix shape does not match storage size");
    }

    MatrixView(VectorView<T> values, std::size_t rows, std::size_t cols, std::size_t stride)
        : values_(values), rows_(rows), cols_(cols), stride_(stride) {
        if (stride < cols) throw ShapeError("row stride is smaller than row width");
        // Use division to avoid overflow in (rows - 1) * stride + cols.
        if (rows && cols && (values.size() < cols || rows - 1 > (values.size() - cols) / stride))
            throw ShapeError("strided matrix exceeds storage");
    }

    [[nodiscard]] std::size_t rows() const noexcept { return rows_; }
    [[nodiscard]] std::size_t cols() const noexcept { return cols_; }
    [[nodiscard]] std::size_t row_stride() const noexcept { return stride_; }
    // Minimal backing span, including any padding between rows.
    [[nodiscard]] VectorView<T> storage() const noexcept {
        return values_.first(rows_ && cols_ ? (rows_ - 1) * stride_ + cols_ : 0);
    }
    // Unchecked like operator(). A zero-width view need not have backing rows.
    [[nodiscard]] VectorView<T> row(std::size_t index) const noexcept {
        return cols_ ? values_.subspan(index * stride_, cols_) : VectorView<T>{};
    }
    [[nodiscard]] T operator()(std::size_t row, std::size_t col) const noexcept {
        return values_[row * stride_ + col];
    }

private:
    VectorView<T> values_;
    std::size_t rows_, cols_, stride_;
};

// Owning, zero-initialized row-major matrix. Element access is unchecked.
template<Scalar T>
class Matrix {
public:
    Matrix(std::size_t rows, std::size_t cols)
        : values_(memory::checked_product(rows, cols)), rows_(rows), cols_(cols) {}
    Matrix(const Matrix&) = default;
    Matrix(Matrix&& other) noexcept
        : values_(std::move(other.values_)), rows_(std::exchange(other.rows_, 0)),
          cols_(std::exchange(other.cols_, 0)) {}
    Matrix& operator=(Matrix other) noexcept {
        values_ = std::move(other.values_);
        rows_ = other.rows_;
        cols_ = other.cols_;
        return *this;
    }

    [[nodiscard]] std::size_t rows() const noexcept { return rows_; }
    [[nodiscard]] std::size_t cols() const noexcept { return cols_; }
    [[nodiscard]] MatrixView<T> view() const & { return {values_.span(), rows_, cols_}; }
    MatrixView<T> view() const && = delete;
    [[nodiscard]] std::span<T> span() & noexcept { return values_.span(); }
    [[nodiscard]] VectorView<T> span() const & noexcept { return values_.span(); }
    VectorView<T> span() const && = delete;
    [[nodiscard]] T* data() noexcept { return values_.data(); }
    [[nodiscard]] const T* data() const noexcept { return values_.data(); }
    T& operator()(std::size_t row, std::size_t col) noexcept {
        return values_[row * cols_ + col];
    }
    T operator()(std::size_t row, std::size_t col) const noexcept {
        return values_[row * cols_ + col];
    }

private:
    friend struct memory::detail::MatrixAccess;
    Matrix(Buffer<T>&& data, std::size_t rows, std::size_t cols)
        : values_(std::move(data)), rows_(rows), cols_(cols) {}

    Buffer<T> values_;
    std::size_t rows_, cols_;
};

}  // namespace radix
