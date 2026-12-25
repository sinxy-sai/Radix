#pragma once

#include "core/buffer_access.hpp"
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

// check_ verifies that the input is a native-endian ndarray of the right
// dtype and layout, without invoking NumPy's conversion machinery. Keep
// natural alignment as a separate requirement, even for contiguous views.
template<radix::Real T>
bool ready(py::handle x) {
    if (!Array<T>::check_(x)) return false;
    const auto a = py::reinterpret_borrow<Array<T>>(x);
    return !a.size() || radix::memory::is_aligned(a.data(), alignof(T));
}

template<class Fn, class... Args>
auto compute(Fn fn, Args... args) {
    py::gil_scoped_release release;
    return fn(args...);
}

// A capsule may outlive all the arrays created by the original caller.
// Take ownership only after creating it successfully. All Radix element
// types are trivially destructible, so the allocation is the only resource.
template<bool Small>
void dispose(PyObject* owner) noexcept {
    void* p = PyCapsule_GetPointer(owner, nullptr);
    if constexpr (Small) radix::memory::detail::release_small(p);
    else radix::memory::detail::release_bytes(
        p, reinterpret_cast<std::uintptr_t>(PyCapsule_GetContext(owner)));
}

template<radix::Scalar T>
py::array array_result(radix::Buffer<T> data, int ndim, const py::ssize_t* shape) {
    auto* ptr = data.data();
    py::object owner;
    if (ptr) {
        const auto bytes = data.size() * sizeof(T);
        const bool small = bytes <= radix::memory::alignment;
        owner = py::reinterpret_steal<py::object>(
            PyCapsule_New(ptr, nullptr, small ? dispose<true> : dispose<false>));
        if (!owner) throw py::error_already_set();
        radix::memory::detail::BufferAccess::detach(data);
        if (!small && PyCapsule_SetContext(owner.ptr(), reinterpret_cast<void*>(bytes)) != 0)
            throw py::error_already_set();
    }
    // Use the NumPy entry points already resolved by pybind11. A null
    // strides pointer asks NumPy for C order without allocating two
    // temporary shape/stride vectors per result.
    const auto& api = py::detail::npy_api::get();
    auto out = py::reinterpret_steal<py::array>(api.PyArray_NewFromDescr_(
        api.PyArray_Type_, py::dtype::of<T>().release().ptr(), ndim, shape, nullptr,
        ptr, py::detail::npy_api::NPY_ARRAY_WRITEABLE_, nullptr));
    if (!out || (owner && api.PyArray_SetBaseObject_(out.ptr(), owner.release().ptr()) < 0))
        throw py::error_already_set();
    return out;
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
