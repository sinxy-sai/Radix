#pragma once

#include "arrays.hpp"
#include <algorithm>
#include <tuple>

namespace binding {

template<class T>
using Unary = radix::Buffer<T> (*)(radix::VectorView<T>);
template<class T>
using Binary = radix::Buffer<T> (*)(radix::VectorView<T>, radix::VectorView<T>);

inline bool scalar_input(py::handle x) noexcept {
    return PyFloat_CheckExact(x.ptr()) || PyLong_CheckExact(x.ptr()) || PyBool_Check(x.ptr());
}

inline double as_double(py::handle x) {
    const double v = PyFloat_AsDouble(x.ptr());
    if (v == -1. && PyErr_Occurred()) throw py::error_already_set();
    return v;
}

template<radix::Real T>
py::object restore(radix::Buffer<T> out, const Array<T>& shape) {
    if (shape.size() != static_cast<py::ssize_t>(out.size()))
        throw radix::ShapeError("unexpected elementwise result length");
    if (shape.ndim() == 0) return py::float_(static_cast<double>(out[0]));
    return array_result(std::move(out), static_cast<int>(shape.ndim()), shape.shape());
}

template<radix::Real T>
py::object run(Unary<T> fn, py::handle input) {
    const auto x = py::reinterpret_borrow<Array<T>>(input);
    return restore(compute(fn, values(x)), x);
}

template<radix::Real T>
py::object run(Binary<T> fn, py::handle left, py::handle right, bool normalized) {
    const auto x = py::reinterpret_borrow<Array<T>>(left);
    const auto y = py::reinterpret_borrow<Array<T>>(right);
    // Same number of elements is insufficient, for example (m,1) and (1,m).
    if (!normalized && (x.ndim() != y.ndim() ||
        (x.ndim() && !std::equal(x.shape(), x.shape() + x.ndim(), y.shape()))))
        throw radix::ShapeError("incompatible input dimensions");
    return restore(compute(fn, values(x), values(y)), x.size() == 1 ? y : x);
}

// Python's public wrappers supply the normalizer positionally. Avoid
// pybind11 argument tuple construction for already normalized arrays.
// The original callable handles all other inputs and keyword arguments.
template<bool Short, class Fn, class... Args>
py::object direct(Fn fn, const Args&... args) {
    const auto& x = std::get<0>(std::tie(args...));
    if constexpr (sizeof...(args) == 2) {
        const auto& y = std::get<1>(std::tie(args...));
        if (x.ndim() != y.ndim() ||
            (x.ndim() && !std::equal(x.shape(), x.shape() + x.ndim(), y.shape()))) return {};
    }
    // Releasing and reacquiring the GIL can cost more than several
    // SIMD instructions. Only bounded, simple arithmetic qualifies.
    if constexpr (Short)
        if (x.nbytes() <= 65536) return restore(fn(values(args)...), x);
    return restore(compute(fn, values(args)...), x);
}

template<bool Short, class T>
py::object direct_array(Unary<T> fn, PyObject* const* args) {
    if (!ready<T>(args[0])) return {};
    return direct<Short>(fn, py::reinterpret_borrow<Array<T>>(args[0]));
}

template<bool Short, class T>
py::object direct_array(Binary<T> fn, PyObject* const* args) {
    if (!ready<T>(args[0]) || !ready<T>(args[1])) return {};
    return direct<Short>(fn, py::reinterpret_borrow<Array<T>>(args[0]),
                         py::reinterpret_borrow<Array<T>>(args[1]));
}

template<auto F32, auto F64, bool Short>
void expose(py::module_ m, const char* name, py::cpp_function fallback) {
    constexpr auto dispatch = +[](PyObject* slow, PyObject* const* args, Py_ssize_t n,
                                   PyObject* keywords) -> PyObject* {
        constexpr int expected = std::same_as<decltype(F32), Unary<float>> ? 2 : 3;
        if (n == expected && !keywords) {
            try {
                if (auto v = direct_array<Short>(F64, args)) return v.release().ptr();
                if (auto v = direct_array<Short>(F32, args)) return v.release().ptr();
            } catch (py::error_already_set& e) {
                e.restore();
                return nullptr;
            } catch (const std::bad_alloc&) {
                return PyErr_NoMemory();
            } catch (const std::exception& e) {
                PyErr_SetString(PyExc_RuntimeError, e.what());
                return nullptr;
            }
        }
        return PyObject_Vectorcall(slow, args, static_cast<std::size_t>(n), keywords);
    };
    static PyMethodDef method{name, reinterpret_cast<PyCFunction>(dispatch),
                              METH_FASTCALL | METH_KEYWORDS, nullptr};
    PyObject* callable = PyCFunction_New(&method, fallback.ptr());
    if (!callable) throw py::error_already_set();
    m.add_object(name, py::reinterpret_steal<py::object>(callable));
}

template<Unary<float> f32, Unary<double> f64, bool Short = false>
void unary(py::module_ m, const char* name, double (*scalar)(double)) {
    expose<f32, f64, Short>(m, name, py::cpp_function([=](py::handle x, py::handle normalize) -> py::object {
        if (scalar_input(x)) return py::float_(scalar(as_double(x)));
        const auto a = normalize.is_none() ? py::reinterpret_borrow<py::object>(x) : normalize(x);
        if (ready<double>(a)) return run(f64, a);
        if (ready<float>(a)) return run(f32, a);
        throw py::type_error("expected a contiguous real array");
    }, py::name(name), py::arg("x"), py::arg("normalize") = py::none()));
}

template<Binary<float> f32, Binary<double> f64, bool Short = false>
void binary(py::module_ m, const char* name, double (*scalar)(double, double)) {
    expose<f32, f64, Short>(m, name, py::cpp_function([=](py::handle x, py::handle y, py::handle normalize) -> py::object {
        if (scalar_input(x) && scalar_input(y))
            return py::float_(scalar(as_double(x), as_double(y)));
        const auto args = normalize.is_none() ? py::make_tuple(x, y) : normalize(x, y).cast<py::tuple>();
        if (args.size() != 2) throw py::type_error("invalid normalized inputs");
        if (ready<double>(args[0]) && ready<double>(args[1]))
            return run(f64, args[0], args[1], !normalize.is_none());
        if (ready<float>(args[0]) && ready<float>(args[1]))
            return run(f32, args[0], args[1], !normalize.is_none());
        throw py::type_error("expected contiguous real arrays of matching dtype");
    }, py::name(name), py::arg("x"), py::arg("y"), py::arg("normalize") = py::none()));
}

// Inputs have been normalized by _arrays.py. Validate the original output
// object without a pybind11 conversion that could silently write to a copy.
template<class T, class Fn, class... Inputs>
py::object into(Fn fn, py::handle out, Inputs... inputs) {
    if (!ready<T>(out) || !(ready<T>(inputs) && ...))
        throw py::type_error("expected aligned contiguous arrays with matching real dtype");
    auto result = py::reinterpret_borrow<Array<T>>(out);
    if (!result.writeable()) throw py::value_error("output is read-only");
    const Array<T> arrays[]{py::reinterpret_borrow<Array<T>>(inputs)...};
    const auto* shape = &arrays[sizeof...(inputs) - 1];
    for (const auto& a : arrays) if (a.size() != 1) shape = &a;
    if (result.ndim() != shape->ndim() ||
        (shape->ndim() && !std::equal(shape->shape(), shape->shape() + shape->ndim(), result.shape())))
        throw radix::ShapeError("incorrect elementwise output dimensions");
    std::span<T> dst(result.mutable_data(), static_cast<std::size_t>(result.size()));
    compute(fn, values(py::reinterpret_borrow<Array<T>>(inputs))..., dst);
    return result;
}

template<auto F32, auto F64>
void unary_into(py::module_ m, const char* name) {
    m.def(name, [](py::handle a, py::handle out) {
        return ready<float>(a) ? into<float>(F32, out, a) : into<double>(F64, out, a);
    });
}

template<auto F32, auto F64>
void binary_into(py::module_ m, const char* name) {
    m.def(name, [](py::handle a, py::handle b, py::handle out) {
        return ready<float>(a) ? into<float>(F32, out, a, b) : into<double>(F64, out, a, b);
    });
}

}  // namespace binding
