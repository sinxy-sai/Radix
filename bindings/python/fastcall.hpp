#pragma once

#include "arrays.hpp"
#include <pybind11/detail/exception_translation.h>
#include "core/execution/context.hpp"
#include <cstdint>
#include <string>
#include <type_traits>
#include <utility>

namespace binding {

// Parse only the common forms. Any unrecognized value, keyword or
// combination delegates to the Python definition, including its errors.
enum class CallForm { elementwise, positional, reduction };

struct CallOptions {
    PyObject* out{};
    PyObject* axis{};
    bool keep{};

    template <std::size_t Arity, CallForm Form>
    bool read(PyObject* const* args, Py_ssize_t n, PyObject* keywords) noexcept {
        if constexpr (Form == CallForm::reduction) {
            if (n == 2)
                axis = args[1];
            else if (n != 1)
                return false;
        } else if (n != Arity)
            return false;
        if (!keywords) return true;
        if constexpr (Form == CallForm::positional) return false;
        for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(keywords); ++i) {
            auto* key = PyTuple_GET_ITEM(keywords, i);
            auto* value = args[n + i];
            if (PyUnicode_CompareWithASCIIString(key, "out") == 0) {
                if (value != Py_None) out = value;
            } else if (PyUnicode_CompareWithASCIIString(key, "device") == 0) {
                if (value != Py_None &&
                    !(PyUnicode_CheckExact(value) && PyUnicode_CompareWithASCIIString(value, "cpu") == 0))
                    return false;
            } else if constexpr (Form == CallForm::reduction) {
                if (PyUnicode_CompareWithASCIIString(key, "axis") == 0 && !axis)
                    axis = value;
                else if (PyUnicode_CompareWithASCIIString(key, "keepdims") == 0 && PyBool_Check(value))
                    keep = value == Py_True;
                else
                    return false;
            } else
                return false;
        }
        return true;
    }
};

inline PyObject* scalar_result(double x) noexcept {
    return PyFloat_FromDouble(x);
}
inline PyObject* scalar_result(bool x) noexcept {
    return PyBool_FromLong(x);
}
inline PyObject* scalar_result(std::int32_t x) noexcept {
    return PyLong_FromLong(x);
}

template <class T> PyObject* scalar_result(std::pair<double, T> values) noexcept {
    auto* tuple = PyTuple_New(2);
    if (!tuple) return nullptr;
    auto* a = scalar_result(values.first);
    auto* b = a ? scalar_result(values.second) : nullptr;
    if (!b) {
        Py_XDECREF(a);
        Py_DECREF(tuple);
        return nullptr;
    }
    PyTuple_SET_ITEM(tuple, 0, a);
    PyTuple_SET_ITEM(tuple, 1, b);
    return tuple;
}

// A positional call with only exact Python floats needs neither array
// descriptors nor exception translation. Preserve normal dispatch for
// subclasses, keyword arguments and scoped devices.
template <auto Scalar, auto General, std::size_t... I> constexpr auto float_entry(std::index_sequence<I...>) {
    if constexpr (std::is_null_pointer_v<decltype(Scalar)>) {
        return General;
    } else {
        return +[](PyObject* module, PyObject* const* args, Py_ssize_t n, PyObject* kw) -> PyObject* {
            static_assert(noexcept(Scalar(static_cast<double>(I)...)));
            if (!kw && n == sizeof...(I) && (PyFloat_CheckExact(args[I]) && ...) &&
                radix::execution::detail::active.device < 0) {
                return scalar_result(Scalar(PyFloat_AS_DOUBLE(args[I])...));
            }
            return General(module, args, n, kw);
        };
    }
}

// Returning an empty handle delegates promotion, uncommon layouts,
// expression building, device selection and diagnostics to Python.
template <std::size_t Arity, CallForm Form = CallForm::elementwise, auto Scalar = nullptr, class Fast>
void fastcall(py::module_ m, const char* name, const char* parameters, Fast) {
    static const std::string slot = std::string("_fallback_") + name;
    constexpr auto general =
        +[](PyObject* module, PyObject* const* args, Py_ssize_t n, PyObject* keywords) -> PyObject* {
        CallOptions options;
        if (options.read<Arity, Form>(args, n, keywords) && radix::execution::detail::active.device < 0) {
            try {
                if constexpr (Form == CallForm::reduction) {
                    if (auto v = Fast{}(args[0], options)) return v.release().ptr();
                } else {
                    if (auto v = Fast{}(args, options.out)) return v.release().ptr();
                }
            } catch (py::error_already_set& e) {
                e.restore();
                return nullptr;
            } catch (...) {
                // Run the same local and global translators as a pybind11
                // call, including ShapeError, SizeOverflowError and LinAlgError.
                py::detail::try_translate_exceptions();
                return nullptr;
            }
        }
        auto* slow = PyObject_GetAttrString(module, slot.c_str());
        if (!slow) return nullptr;
        auto* result = PyObject_Vectorcall(slow, args, static_cast<std::size_t>(n), keywords);
        Py_DECREF(slow);
        return result;
    };
    constexpr auto dispatch = float_entry<Scalar, general>(std::make_index_sequence<Arity>{});
    const auto owner = m.attr("__name__").cast<std::string>();
    m.def((std::string("_fast_") + name).c_str(), [name, parameters, dispatch, owner](py::function fallback) {
        // Binding to a module gives CPython a normal qualified name and a
        // by-name pickle reduction. The module owns the Python fallback, so
        // the only per-specialization static data are ordinary C++ strings.
        auto module = py::module_::import(owner.c_str());
        module.attr(slot.c_str()) = fallback;
        static const auto doc = std::string(name) + "($module, " + parameters + ")\n--\n\n" +
                                py::str(fallback.attr("__doc__")).cast<std::string>();
        static PyMethodDef method{name, reinterpret_cast<PyCFunction>(dispatch),
                                  METH_FASTCALL | METH_KEYWORDS, doc.c_str()};
        auto* fn = PyCFunction_NewEx(&method, module.ptr(), fallback.attr("__module__").ptr());
        if (!fn) throw py::error_already_set();
        return py::reinterpret_steal<py::object>(fn);
    });
}

template <class T> bool dense(PyObject* value) {
    return Py_TYPE(value) == py::detail::npy_api::get().PyArray_Type_ && ready<T>(value);
}

} // namespace binding
