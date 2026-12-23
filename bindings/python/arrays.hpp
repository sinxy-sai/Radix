#pragma once

#include <radix/core/matrix.hpp>
#include <pybind11/complex.h>
#include <pybind11/numpy.h>

#include <cstdint>
#include <memory>
#include <utility>

namespace py = pybind11;
namespace binding {

// Python normalizes dtype and layout before dispatch. Disable implicit casts
// on every overload so double arrays cannot match the float overload.
template<class T>
using Array = py::array_t<T, py::array::c_style>;

template<class T>
std::span<const T> values(const Array<T>& a, int rank = -1) {
    if (rank >= 0 && a.ndim() != rank) throw py::value_error("unexpected array rank");
    if (reinterpret_cast<std::uintptr_t>(a.data()) % alignof(T))
        throw py::value_error("unaligned input buffer");
    return {a.data(), static_cast<std::size_t>(a.size())};
}

template<radix::Real T>
radix::MatrixView<T> matrix(const Array<T>& a) {
    const auto data = values(a, 2);
    return {data, static_cast<std::size_t>(a.shape(0)), static_cast<std::size_t>(a.shape(1))};
}

template<class Fn, class... Args>
auto compute(Fn fn, Args... args) {
    py::gil_scoped_release release;
    return fn(args...);
}

// Transfer ownership of the allocation to the ndarray, including its slices.
template<class T, class Owner>
py::array_t<T> output(Owner result, py::array::ShapeContainer shape) {
    auto owner = std::make_unique<Owner>(std::move(result));
    py::capsule lifetime(owner.get(), [](void* p) { delete static_cast<Owner*>(p); });
    const auto data = owner.release()->data();
    return py::array_t<T>(shape, data, lifetime);
}

template<radix::Real T>
py::array_t<T> output(radix::Matrix<T> result) {
    const auto rows = static_cast<py::ssize_t>(result.rows());
    const auto cols = static_cast<py::ssize_t>(result.cols());
    return output<T>(std::move(result), {rows, cols});
}

}  // namespace binding
