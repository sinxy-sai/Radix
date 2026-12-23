#pragma once

#include <radix/core/buffer.hpp>
#include <pybind11/complex.h>
#include <pybind11/numpy.h>

#include <memory>
#include <utility>

namespace py = pybind11;
namespace binding {

// Python normalizes dtype and layout before dispatch. Disable implicit casts
// on every overload so double arrays cannot match the float overload.
template<class T>
using Array = py::array_t<T, py::array::c_style>;

template<class T>
std::span<const T> values(const Array<T>& a) {
    if (a.size() && !radix::memory::is_aligned(a.data(), alignof(T)))
        throw py::value_error("unaligned input buffer");
    return {a.data(), static_cast<std::size_t>(a.size())};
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

}  // namespace binding
