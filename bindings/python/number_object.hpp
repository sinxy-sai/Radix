#pragma once

#include <radix/core/error.hpp>
#include <pybind11/pybind11.h>

#include <memory>
#include <new>
#include <type_traits>
#include <utility>

namespace binding::numbers {
namespace py = pybind11;

// CPython calls the number slots directly, including for reflected
// operations. Keep the value in the Python allocation, without a separate
// holder, instance registry, or argument tuple on each arithmetic call.
template<class T>
struct Number {
    PyObject_HEAD
    T value;
    static inline PyTypeObject type = {PyVarObject_HEAD_INIT(nullptr, 0)};
    static inline PyNumberMethods slots{};

    static bool check(PyObject* obj) noexcept { return PyObject_TypeCheck(obj, &type); }
    static const T& get(PyObject* obj) noexcept { return reinterpret_cast<Number*>(obj)->value; }

    static PyObject* make(T value, PyTypeObject* cls = &type) noexcept {
        static_assert(std::is_nothrow_move_constructible_v<T>);
        // Only the exact, fixed-size, non-GC type needs no subclass slots.
        auto* obj = cls == &type ? reinterpret_cast<PyObject*>(PyObject_New(Number, cls))
                                 : cls->tp_alloc(cls, 0);
        if (obj) std::construct_at(&reinterpret_cast<Number*>(obj)->value, std::move(value));
        return obj;
    }

    // Allocate and initialize the exact type in a single CPython call.
    // The prvalue is constructed directly in the result's storage.
    template<class Factory>
    static PyObject* make_result(Factory fn) {
        static_assert(std::is_nothrow_default_constructible_v<T>);
        auto* obj = PyObject_New(Number, &type);
        if (!obj) return nullptr;
        try {
            ::new (static_cast<void*>(&obj->value)) T(fn());
        } catch (...) {
            // tp_dealloc expects a live value, even on allocation failure.
            std::construct_at(&obj->value);
            Py_DECREF(obj);
            throw;
        }
        return reinterpret_cast<PyObject*>(obj);
    }

    static void destroy(PyObject* obj) noexcept {
        std::destroy_at(&reinterpret_cast<Number*>(obj)->value);
        Py_TYPE(obj)->tp_free(obj);
    }

    static void publish(py::module_ m, const char* name, const char* qualified, const char* doc) {
        if (!(type.tp_flags & Py_TPFLAGS_READY)) {
            type.tp_name = qualified;
            type.tp_doc = doc;
            type.tp_basicsize = sizeof(Number);
            type.tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE;
            type.tp_as_number = &slots;
            type.tp_dealloc = destroy;
            type.tp_hash = PyObject_HashNotImplemented;
            if (PyType_Ready(&type) < 0) throw py::error_already_set();
        }
        m.attr(name) = py::handle(reinterpret_cast<PyObject*>(&type));
    }
};

inline PyObject* zero_division = nullptr;

// No C++ exception may cross a CPython slot boundary.
template<class Fn>
PyObject* checked(Fn fn) noexcept {
    try {
        return fn();
    } catch (py::error_already_set& e) {
        e.restore();
    } catch (const radix::DivisionByZero& e) {
        PyErr_SetString(zero_division, e.what());
    } catch (const std::overflow_error& e) {
        PyErr_SetString(PyExc_OverflowError, e.what());
    } catch (const std::invalid_argument& e) {
        PyErr_SetString(PyExc_ValueError, e.what());
    } catch (const std::bad_alloc&) {
        PyErr_NoMemory();
    } catch (const std::exception& e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
    } catch (...) {
        PyErr_SetString(PyExc_RuntimeError, "unexpected Radix number error");
    }
    return nullptr;
}

template<class T>
PyObject* compare(const T& a, const T& b, int op) noexcept {
    const auto order = a <=> b;
    switch (op) {
        case Py_EQ: return Py_NewRef(order == 0 ? Py_True : Py_False);
        case Py_NE: return Py_NewRef(order != 0 ? Py_True : Py_False);
        case Py_LE: return Py_NewRef(order <= 0 ? Py_True : Py_False);
        case Py_LT: return Py_NewRef(order < 0 ? Py_True : Py_False);
        case Py_GE: return Py_NewRef(order >= 0 ? Py_True : Py_False);
        case Py_GT: return Py_NewRef(order > 0 ? Py_True : Py_False);
        default: Py_RETURN_NOTIMPLEMENTED;
    }
}
}  // namespace binding::numbers
