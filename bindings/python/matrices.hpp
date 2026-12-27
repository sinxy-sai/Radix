#pragma once

#include "arrays.hpp"
#include "core/memory/matrix_access.hpp"

namespace binding::matrices {
using namespace radix;

template <Real T> MatrixView<T> matrix(const binding::Array<T>& a) {
    if (a.ndim() != 2) throw ShapeError("expected a matrix");
    return {binding::values(a), static_cast<std::size_t>(a.shape(0)), static_cast<std::size_t>(a.shape(1))};
}

template <Real T> py::array result(Matrix<T> m) {
    const py::ssize_t shape[]{static_cast<py::ssize_t>(m.rows()), static_cast<py::ssize_t>(m.cols())};
    return binding::array_result(memory::detail::MatrixAccess::take(std::move(m)), 2, shape);
}

template <Real T> py::array result(Buffer<T> v) {
    const auto size = static_cast<py::ssize_t>(v.size());
    return binding::array_result(std::move(v), 1, &size);
}

} // namespace binding::matrices
