#pragma once

#include "core/memory/matrix_access.hpp"
#include <radix/linalg/factorization.hpp>
#include <algorithm>
#include <cmath>
#include <limits>

namespace radix::linalg::detail {

using memory::detail::MatrixAccess;

inline bool diagonal(MatrixView<double> a) noexcept {
    for (std::size_t i = 0; i < a.rows(); ++i) {
        for (std::size_t j = 0; j < i; ++j)
            if (a(i, j) != 0) return false;
        for (std::size_t j = i + 1; j < a.cols(); ++j)
            if (a(i, j) != 0) return false;
    }
    return true;
}

inline double finite_entry(double x) {
    if (!(std::abs(x) <= std::numeric_limits<double>::max()))
        throw std::invalid_argument("expected finite matrix entries");
    return x;
}

template <Real T> Matrix<double> copy_finite(MatrixView<T> src) {
    auto dst = MatrixAccess::output<double>(src.rows(), src.cols());
    for (std::size_t i = 0; i < src.rows(); ++i)
        for (std::size_t j = 0; j < src.cols(); ++j) dst(i, j) = finite_entry(src(i, j));
    return dst;
}

template <Real T> Matrix<double> square_copy(MatrixView<T> src) {
    if (src.rows() != src.cols()) throw ShapeError("expected a square matrix");
    return copy_finite(src);
}

template <Real T> Matrix<T> cast_result(Matrix<double>&& values) {
    if constexpr (std::same_as<T, double>) return std::move(values);
    auto result = MatrixAccess::output<T>(values.rows(), values.cols());
    std::transform(values.span().begin(), values.span().end(), result.data(),
                   [](double x) { return static_cast<T>(x); });
    return result;
}

} // namespace radix::linalg::detail
