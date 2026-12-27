#pragma once

#include "buffer_access.hpp"
#include <radix/core/matrix.hpp>

namespace radix::memory::detail {

struct MatrixAccess {
    // Only when every element will be initialized before publication.
    template <Scalar T> static Matrix<T> output(std::size_t rows, std::size_t cols) {
        return Matrix<T>(BufferAccess::output<T>(checked_product(rows, cols)), rows, cols);
    }

    template <Scalar T> static Buffer<T> take(Matrix<T>&& matrix) noexcept {
        matrix.rows_ = matrix.cols_ = 0;
        return std::move(matrix.values_);
    }
};

} // namespace radix::memory::detail
