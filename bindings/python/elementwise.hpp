#pragma once

#include "strided.hpp"
#include <radix/core/execution.hpp>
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

// The public function is the fallback. Common positional calls need neither
// a Python frame nor a separate device query through pybind11. Only accept
// exact built-in types here so expression objects always reach Python.
template<class T>
bool numpy_scalar(PyObject* obj) {
    static auto* type = py::dtype::of<T>().attr("type").ptr();
    return reinterpret_cast<PyObject*>(Py_TYPE(obj)) == type;
}

template<class T, auto Kernel, auto Write, auto Scalar, bool Short, std::size_t... I>
py::object direct(PyObject* const* args, PyObject* out, std::index_sequence<I...>) {
    if (!out && (numpy_scalar<T>(args[I]) && ...))
        return py::float_(static_cast<double>(Scalar(static_cast<T>(as_double(args[I]))...)));
    const auto* type = py::detail::npy_api::get().PyArray_Type_;
    if (!((Py_TYPE(args[I]) == type && ready<T>(args[I])) && ...)) return {};
    auto run = [&](const Array<T>& x, const auto&... rest) -> py::object {
        if (!(equal_shape(x, rest) && ...)) return {};
        // Limit GIL retention for operations with expensive rounding repairs.
        const bool small = x.nbytes() <= (Short ? 65536 : 256);
        if (out) {
            if (Py_TYPE(out) != type || !ready<T>(out)) return {};
            auto dst = py::reinterpret_borrow<Array<T>>(out);
            if (!dst.writeable() || !equal_shape(x, dst)) return {};
            // Leave partial overlap and its exception translation to pybind11.
            auto safe = [&](const Array<T>& src) {
                auto a = reinterpret_cast<std::uintptr_t>(src.data());
                auto b = reinterpret_cast<std::uintptr_t>(dst.data());
                return a == b || std::max(a,b)-std::min(a,b) >= static_cast<std::size_t>(dst.nbytes());
            };
            if (!safe(x) || !(safe(rest) && ...)) return {};
            std::span<T> data(dst.mutable_data(), static_cast<std::size_t>(dst.size()));
            if (small) Write(values(x), values(rest)..., data);
            else compute(Write, values(x), values(rest)..., data);
            return dst;
        }
        if (small) return restore(Kernel(values(x), values(rest)...), x);
        return restore(compute(Kernel, values(x), values(rest)...), x);
    };
    return run(py::reinterpret_borrow<Array<T>>(args[I])...);
}

template<auto F32, auto F64, auto I32, auto I64, auto S32, auto S64, bool Short, std::size_t... I>
void fast_entry(py::module_ m, const char* name, std::index_sequence<I...>) {
    constexpr auto dispatch = +[](PyObject* slow, PyObject* const* args, Py_ssize_t n,
                                   PyObject* keywords) -> PyObject* {
        const bool output = keywords && PyTuple_GET_SIZE(keywords) == 1 &&
                            PyUnicode_CompareWithASCIIString(PyTuple_GET_ITEM(keywords,0),"out") == 0;
        if (n == sizeof...(I) && (!keywords || output) && radix::execution::current_context().device < 0) {
            try {
                auto* out = output && args[n]!=Py_None ? args[n] : nullptr;
                if (!out && (scalar_input(args[I]) && ...))
                    return PyFloat_FromDouble(S64(as_double(args[I])...));
                using Indices = std::index_sequence<I...>;
                if (auto v = direct<double, F64, I64, S64, Short>(args, out, Indices{})) return v.release().ptr();
                if (auto v = direct<float, F32, I32, S32, Short>(args, out, Indices{})) return v.release().ptr();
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
    m.def((std::string("_fast_") + name).c_str(), [name, dispatch](py::function fallback) {
        // PyCFunction keeps the original Python function alive as its self.
        static const auto doc = py::str(fallback.attr("__doc__")).cast<std::string>();
        static PyMethodDef method{name, reinterpret_cast<PyCFunction>(dispatch),
                                  METH_FASTCALL | METH_KEYWORDS, doc.c_str()};
        auto* fn = PyCFunction_NewEx(&method, fallback.ptr(), fallback.attr("__module__").ptr());
        if (!fn) throw py::error_already_set();
        return py::reinterpret_steal<py::object>(fn);
    });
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
    fast_entry<f32, f64, I32, I64, S32, S64, Short>(m, name, std::make_index_sequence<1>{});
    m.def(name, [=](py::handle x, py::handle normalize) -> py::object {
        if (scalar_input(x)) return py::float_(S64(as_double(x)));
        const auto a = normalize.is_none() ? py::reinterpret_borrow<py::object>(x) : normalize(x);
        if (ready<double>(a)) return run(f64, a);
        if (ready<float>(a)) return run(f32, a);
        if (py::array_t<float, 0>::check_(a)) return strided<float>(I32, py::none(), a);
        return strided<double>(I64, py::none(), a);
    }, py::arg("x"), py::arg("normalize") = py::none());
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
    fast_entry<f32, f64, I32, I64, S32, S64, Short>(m, name, std::make_index_sequence<2>{});
    m.def(name, [=](py::handle x, py::handle y, py::handle normalize) -> py::object {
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
    }, py::arg("x"), py::arg("y"), py::arg("normalize") = py::none());
}

// The operation name is shared by the allocating and preallocated APIs.
#define RADIX_BIND_KERNEL(kind, ns, name, small)                                               \
    binding::kind<ns::name<float>, ns::name<double>, ns::name##_into<float>,                  \
                  ns::name##_into<double>, ns::name<float>, ns::name<double>, small>(m, #name)

}  // namespace binding
