#pragma once

#include "strided.hpp"
#include <algorithm>
#include <tuple>
#include <string>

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

template<radix::Real T, class Into>
py::object run(Binary<T> fn, Into write, py::handle left, py::handle right) {
    const auto x = py::reinterpret_borrow<Array<T>>(left);
    const auto y = py::reinterpret_borrow<Array<T>>(right);
    if (equal_shape(x, y) || (x.size() == 1 && x.ndim() <= y.ndim()))
        return restore(compute(fn, values(x), values(y)), y);
    if (y.size() == 1 && y.ndim() <= x.ndim()) return restore(compute(fn, values(x), values(y)), x);
    return strided<T>(write, py::none(), left, right);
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

// Match exact NumPy scalar types only. Subclasses and mixed inputs still
// use the public normalization rules. NumPy owns both type objects.
template<class T>
bool numpy_scalar(PyObject* obj) {
    static auto* type = py::dtype::of<T>().attr("type").ptr();
    return reinterpret_cast<PyObject*>(Py_TYPE(obj)) == type;
}

template<class T, auto Scalar, bool BinaryOp>
PyObject* direct_scalar(PyObject* const* args) {
    if (!numpy_scalar<T>(args[0])) return nullptr;
    if constexpr (BinaryOp) {
        if (!numpy_scalar<T>(args[1])) return nullptr;
        return PyFloat_FromDouble(Scalar(static_cast<T>(as_double(args[0])), static_cast<T>(as_double(args[1]))));
    } else {
        return PyFloat_FromDouble(Scalar(static_cast<T>(as_double(args[0]))));
    }
}

template<auto F32, auto F64, auto S32, auto S64, bool Short>
void expose(py::module_ m, const char* name, py::cpp_function fallback) {
    constexpr auto dispatch = +[](PyObject* slow, PyObject* const* args, Py_ssize_t n,
                                   PyObject* keywords) -> PyObject* {
        constexpr int expected = std::same_as<decltype(F32), Unary<float>> ? 2 : 3;
        if (n == expected && !keywords) {
            try {
                if (auto v = direct_array<Short>(F64, args)) return v.release().ptr();
                if (auto v = direct_array<Short>(F32, args)) return v.release().ptr();
                if (auto* v = direct_scalar<double, S64, expected == 3>(args)) return v;
                if (auto* v = direct_scalar<float, S32, expected == 3>(args)) return v;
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

template<Unary<float> f32, Unary<double> f64, auto I32, auto I64,
         float (*S32)(float), double (*S64)(double), bool Short = false>
void unary(py::module_ m, const char* name) {
    m.def((std::string(name) + "_into").c_str(), [](py::handle x, py::handle out, py::handle normalize) {
        if (ready<double>(x)) return into<double, Short>(I64, out, x);
        if (ready<float>(x)) return into<float, Short>(I32, out, x);
        const auto a = normalize(x);
        return py::array_t<float, 0>::check_(a) ? into<float>(I32, out, a) : into<double>(I64, out, a);
    });
    expose<f32, f64, S32, S64, Short>(m, name, py::cpp_function([=](py::handle x, py::handle normalize) -> py::object {
        if (scalar_input(x)) return py::float_(S64(as_double(x)));
        const auto a = normalize.is_none() ? py::reinterpret_borrow<py::object>(x) : normalize(x);
        if (ready<double>(a)) return run(f64, a);
        if (ready<float>(a)) return run(f32, a);
        if (py::array_t<float, 0>::check_(a)) return strided<float>(I32, py::none(), a);
        return strided<double>(I64, py::none(), a);
    }, py::name(name), py::arg("x"), py::arg("normalize") = py::none()));
}

template<Binary<float> f32, Binary<double> f64, auto I32, auto I64,
         float (*S32)(float, float), double (*S64)(double, double), bool Short = false>
void binary(py::module_ m, const char* name) {
    m.def((std::string(name) + "_into").c_str(), [](py::handle x, py::handle y, py::handle out,
                                                  py::handle normalize) {
        if (ready<double>(x) && ready<double>(y)) return into<double, Short>(I64, out, x, y);
        if (ready<float>(x) && ready<float>(y)) return into<float, Short>(I32, out, x, y);
        const auto args = normalize(x, y).cast<py::tuple>();
        if (args.size() != 2) throw py::type_error("invalid normalized inputs");
        return py::array_t<float, 0>::check_(args[0]) ? into<float>(I32, out, args[0], args[1])
                                                      : into<double>(I64, out, args[0], args[1]);
    });
    expose<f32, f64, S32, S64, Short>(m, name, py::cpp_function([=](py::handle x, py::handle y, py::handle normalize) -> py::object {
        if (scalar_input(x) && scalar_input(y))
            return py::float_(S64(as_double(x), as_double(y)));
        const auto args = normalize.is_none() ? py::make_tuple(x, y) : normalize(x, y).cast<py::tuple>();
        if (args.size() != 2) throw py::type_error("invalid normalized inputs");
        if (ready<double>(args[0]) && ready<double>(args[1]))
            return run(f64, I64, args[0], args[1]);
        if (ready<float>(args[0]) && ready<float>(args[1]))
            return run(f32, I32, args[0], args[1]);
        if (py::array_t<float, 0>::check_(args[0]))
            return strided<float>(I32, py::none(), args[0], args[1]);
        return strided<double>(I64, py::none(), args[0], args[1]);
    }, py::name(name), py::arg("x"), py::arg("y"), py::arg("normalize") = py::none()));
}

// The operation name is shared by the allocating and preallocated APIs.
#define RADIX_BIND_KERNEL(kind, ns, name, small)                                               \
    binding::kind<ns::name<float>, ns::name<double>, ns::name##_into<float>,                  \
                  ns::name##_into<double>, ns::name<float>, ns::name<double>, small>(m, #name)

}  // namespace binding
