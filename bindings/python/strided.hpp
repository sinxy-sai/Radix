#pragma once

#include "arrays.hpp"
#include "core/array/line.hpp"
#include <radix/core/iterator.hpp>
#include <array>
#include <tuple>

namespace binding {

// Accept only native aligned NumPy buffers. Leave casts, subclasses, bad
// shapes and misaligned strides to the general argument normalizer.
template <radix::Scalar T> bool native_view(PyObject* arg) {
    if (Py_TYPE(arg) != py::detail::npy_api::get().PyArray_Type_ || !py::array_t<T, 0>::check_(arg))
        return false;
    const auto a = py::reinterpret_borrow<py::array>(arg);
    if (a.size() && !radix::memory::is_aligned(a.data(), alignof(T))) return false;
    for (py::ssize_t i = 0; i < a.ndim(); ++i)
        if (a.shape(i) > 1 && a.strides(i) % static_cast<py::ssize_t>(sizeof(T))) return false;
    return true;
}

// A dtype check without NumPy's forcecast. ArrayView holds the signed strides
// while Python arguments keep the underlying owner alive across GIL release.
template <class T> radix::ArrayView<T> borrow(py::handle h) {
    using Value = std::remove_const_t<T>;
    if (!py::array_t<Value, 0>::check_(h)) throw py::type_error("expected a matching native array dtype");
    const auto a = py::reinterpret_borrow<py::array>(h);
    if constexpr (!std::is_const_v<T>) {
        if (!a.writeable()) throw py::value_error("output is read-only");
    }
    if (a.size() && !radix::memory::is_aligned(a.data(), alignof(Value)))
        throw py::type_error("unaligned array data");
    radix::Shape shape;
    radix::Strides strides;
    shape.reserve(a.ndim());
    strides.reserve(a.ndim());
    constexpr auto unit = static_cast<py::ssize_t>(sizeof(T));
    for (py::ssize_t i = 0; i < a.ndim(); ++i) {
        shape.push_back(static_cast<std::size_t>(a.shape(i)));
        if (a.shape(i) > 1 && a.strides(i) % unit) throw py::type_error("misaligned array stride");
        strides.push_back(a.shape(i) > 1 ? a.strides(i) / unit : 0);
    }
    const auto [lo, hi] = radix::offset_range(shape, strides);
    const auto width = static_cast<std::size_t>(hi - lo + 1);
    (void)radix::memory::checked_product(width, sizeof(T));
    auto* data = static_cast<T*>(const_cast<void*>(a.data()));
    return {{width ? data + lo : data, width},
            std::move(shape),
            std::move(strides),
            static_cast<std::size_t>(-lo)};
}

template <class T, class Fn, class... Inputs> py::object strided(Fn fn, py::handle out, Inputs... inputs) {
    const auto args = std::make_tuple(borrow<const T>(inputs)...);
    auto evaluate = [&](const radix::ArrayView<T>& dst) {
        py::gil_scoped_release release;
        std::apply([&](const auto&... src) { radix::map_into(dst, fn, src...); }, args);
    };
    if (!out.is_none()) {
        evaluate(borrow<T>(out));
        return py::reinterpret_borrow<py::object>(out);
    }
    radix::Shape shape;
    std::apply([&](const auto&... src) { ((shape = radix::broadcast_shape(shape, src.shape())), ...); },
               args);
    auto result = radix::memory::detail::BufferAccess::output<T>(radix::element_count(shape));
    const std::vector<py::ssize_t> dims(shape.begin(), shape.end());
    // Preserve column-major traversal for matching transposes. The result
    // has independent storage, and all operands can share one vector loop.
    if (shape.size() > 1 && result.size() &&
        ((py::reinterpret_borrow<py::array>(inputs).flags() & py::array::f_style) && ...) &&
        std::apply([&](const auto&... src) { return ((src.shape() == shape) && ...); }, args)) {
        auto steps = radix::contiguous_strides(radix::Shape(shape.rbegin(), shape.rend()));
        std::reverse(steps.begin(), steps.end());
        evaluate(radix::ArrayView<T>(result.span(), shape, steps));
        for (auto& s : steps) s *= sizeof(T);
        return array_result(std::move(result), static_cast<int>(dims.size()), dims.data(), steps.data());
    }
    evaluate(radix::ArrayView<T>(result.span(), shape));
    if (shape.empty()) return py::float_(static_cast<double>(result[0]));
    return array_result(std::move(result), static_cast<int>(dims.size()), dims.data());
}

// Fast path for equal-precision array arguments. The one-dimensional
// case can describe each operand with a pointer and one signed stride.
// More general layouts share the standard ArrayView validation.
template <radix::Real T>
bool read_line(const py::array& a, radix::detail::Line<const T>& view, std::span<const T>& storage) {
    if (a.ndim() != 1 || !a.size()) return false;
    const auto n = static_cast<std::size_t>(a.size());
    const auto step = n == 1 ? 0 : a.strides(0) / static_cast<py::ssize_t>(sizeof(T));
    // native_view already checked the stride alignment. In element
    // units the magnitude of the byte stride fits even for PY_SSIZE_T_MIN.
    const auto magnitude = static_cast<std::size_t>(step < 0 ? -step : step);
    const auto extent = radix::memory::checked_product(n - 1, magnitude);
    (void)radix::memory::checked_product(extent + 1, sizeof(T));
    const auto* data = static_cast<const T*>(a.data());
    view = {data, step};
    storage = {step < 0 ? data - extent : data, extent + 1};
    return true;
}

template <radix::Real T, class Fn, std::size_t... I>
py::object view_entry(PyObject* const* args, PyObject* out, Fn write, bool fast, std::index_sequence<I...>,
                      radix::detail::DirectLine<T> direct) {
    if (!(native_view<T>(args[I]) && ...) || (out && !native_view<T>(out))) return {};
    auto general = [&] { return strided<T>(write, py::handle(out ? out : Py_None), py::handle(args[I])...); };
    constexpr std::size_t count = sizeof...(I);
    using View = radix::detail::Line<const T>;
    std::array<View, count> src;
    std::array<std::span<const T>, count> storage;
    py::ssize_t size = 1;
    for (std::size_t i = 0; i < count; ++i) {
        const auto a = py::reinterpret_borrow<py::array>(args[i]);
        if (!read_line<T>(a, src[i], storage[i])) return general();
        if (a.size() != 1) {
            if (size != 1 && size != a.size()) return general();
            size = a.size();
        }
    }
    auto evaluate = [&](radix::detail::Line<T> dst) {
        constexpr auto invoke = +[](const void* f, const radix::VectorView<T>* inputs, std::span<T> output) {
            (*static_cast<const Fn*>(f))(inputs[I]..., output);
        };
        const auto n = static_cast<std::size_t>(size);
        if (n <= (fast ? 65536 : 256) / sizeof(T)) {
            radix::detail::map_line<T>(n, dst, src, invoke, &write, direct);
        } else {
            py::gil_scoped_release release;
            radix::detail::map_line<T>(n, dst, src, invoke, &write, direct);
        }
    };
    if (out) {
        const auto dst = py::reinterpret_borrow<py::array>(out);
        View v;
        std::span<const T> target;
        if (!dst.writeable() || dst.size() != size || !read_line<T>(dst, v, target) || (size > 1 && !v.step))
            return general();
        for (std::size_t i = 0; i < count; ++i) {
            if (v.data == src[i].data && v.step == src[i].step) continue;
            // The full overlap checker also handles disjoint even/odd slices.
            if (radix::memory::overlaps(target, storage[i])) return general();
        }
        evaluate({const_cast<T*>(v.data), v.step});
        return dst;
    }
    auto result = radix::memory::detail::BufferAccess::output<T>(static_cast<std::size_t>(size));
    evaluate({result.data(), 1});
    return array_result(std::move(result), 1, &size);
}

inline bool equal_shape(const py::array& a, const py::array& b) {
    return a.ndim() == b.ndim() && (!a.ndim() || std::equal(a.shape(), a.shape() + a.ndim(), b.shape()));
}

template <class T, bool Short = false, class Fn, class... Inputs>
py::object into(Fn fn, py::handle out, Inputs... inputs) {
    if (!out.is_none() && ready<T>(out) && (ready<T>(inputs) && ...)) {
        auto result = py::reinterpret_borrow<Array<T>>(out);
        if (!result.writeable()) throw py::value_error("output is read-only");
        if ((equal_shape(result, py::reinterpret_borrow<Array<T>>(inputs)) && ...)) {
            std::span<T> dst(result.mutable_data(), static_cast<std::size_t>(result.size()));
            if (Short && result.nbytes() <= 65536)
                fn(values(py::reinterpret_borrow<Array<T>>(inputs))..., dst);
            else
                compute(fn, values(py::reinterpret_borrow<Array<T>>(inputs))..., dst);
            return result;
        }
    }
    return strided<T>(fn, out, inputs...);
}

} // namespace binding
