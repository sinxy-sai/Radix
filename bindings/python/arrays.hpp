#pragma once

#include "core/memory/buffer_access.hpp"
#include <radix/core/array.hpp>
#include <pybind11/complex.h>
#include <pybind11/numpy.h>

#include <memory>
#include <utility>

namespace py = pybind11;
namespace binding {

// Python normalizes dtype and layout before dispatch. Disable implicit casts
// on every overload so double arrays cannot match the float overload.
template <class T> using Array = py::array_t<T, py::array::c_style>;

template <class T> std::span<const T> values(const Array<T>& a) {
    if (a.size() && !radix::memory::is_aligned(a.data(), alignof(T)))
        throw py::value_error("unaligned input buffer");
    return {a.data(), static_cast<std::size_t>(a.size())};
}

// For a direct kernel, compare the
// NumPy type number before asking for a full descriptor equivalence test.
// A non-native byte order or unaligned nonempty view must be normalized.
template <class T> bool ready(py::handle x) {
    if (!py::array::check_(x)) return false;
    const auto a = py::reinterpret_borrow<py::array>(x);
    if (!(a.flags() & py::array::c_style)) return false;
    const auto dtype = a.dtype();
    if (dtype.num() != py::detail::npy_format_descriptor<T>::value) return false;
    if (dtype.byteorder() != '=' && !Array<T>::check_(x)) return false;
    return radix::memory::is_aligned(a.data(), alignof(T)) || !a.size();
}

// Preserve the NumPy scalar dtype of typed collective and component results.
template <class T> py::object typed_scalar_result(T value) {
    const auto& api = py::detail::npy_api::get();
    auto* raw = api.PyArray_Scalar_(&value, py::dtype::of<T>().ptr(), nullptr);
    if (!raw) throw py::error_already_set();
    return py::reinterpret_steal<py::object>(raw);
}

template <class Fn, class... Args> auto compute(Fn fn, Args... args) {
    py::gil_scoped_release release;
    return fn(args...);
}

// A capsule may outlive all the arrays created by the original caller.
// Take ownership only after creating it successfully. All Radix element
// types are trivially destructible, so the allocation is the only resource.
template <bool Small> void dispose(PyObject* owner) noexcept {
    void* p = PyCapsule_GetPointer(owner, nullptr);
    const auto cookie = Small ? 0 : reinterpret_cast<std::uintptr_t>(PyCapsule_GetContext(owner));
    radix::memory::detail::BufferAccess::release(p, cookie);
}

template <radix::Storage T>
py::array owned_array(T* ptr, py::object owner, int ndim, const py::ssize_t* shape,
                      const py::ssize_t* strides = nullptr) {
    // Use the NumPy entry points already resolved by pybind11. A null
    // strides pointer asks NumPy for C order without allocating two
    // temporary shape/stride vectors per result.
    const auto& api = py::detail::npy_api::get();
    using Dtype = std::conditional_t<std::same_as<T, radix::Mask>, bool, T>;
    auto out = py::reinterpret_steal<py::array>(
        api.PyArray_NewFromDescr_(api.PyArray_Type_, py::dtype::of<Dtype>().release().ptr(), ndim, shape,
                                  strides, ptr, py::detail::npy_api::NPY_ARRAY_WRITEABLE_, nullptr));
    if (!out || (owner && api.PyArray_SetBaseObject_(out.ptr(), owner.release().ptr()) < 0))
        throw py::error_already_set();
    return out;
}

template <radix::Storage T>
py::array array_result(radix::Buffer<T> data, int ndim, const py::ssize_t* shape,
                       const py::ssize_t* strides = nullptr) {
    auto* ptr = data.data();
    py::object owner;
    if (ptr) {
        const auto cookie = radix::memory::detail::BufferAccess::cookie(data);
        const bool small = cookie == 0;
        owner = py::reinterpret_steal<py::object>(
            PyCapsule_New(ptr, nullptr, small ? dispose<true> : dispose<false>));
        if (!owner) throw py::error_already_set();
        radix::memory::detail::BufferAccess::detach(data);
        if (!small && PyCapsule_SetContext(owner.ptr(), reinterpret_cast<void*>(cookie)) != 0)
            throw py::error_already_set();
    }
    return owned_array(ptr, std::move(owner), ndim, shape, strides);
}

// Keep the PMR allocation and its allocator together for the entire
// lifetime of the ndarray, including any slices of the original result.
template <radix::Storage T> py::array array_result(radix::Array<T>&& data) {
    using Owner = radix::Array<T>;
    auto* ptr = data.size() ? data.data() : nullptr;
    const std::vector<py::ssize_t> dims(data.shape().begin(), data.shape().end());
    py::object owner;
    if (data.size()) {
        auto storage = std::make_unique<Owner>(std::move(data));
        owner =
            py::reinterpret_steal<py::object>(PyCapsule_New(storage.get(), nullptr, [](PyObject* capsule) {
                delete static_cast<Owner*>(PyCapsule_GetPointer(capsule, nullptr));
            }));
        if (!owner) throw py::error_already_set();
        storage.release();
    }
    return owned_array(ptr, std::move(owner), static_cast<int>(dims.size()), dims.data());
}

} // namespace binding
