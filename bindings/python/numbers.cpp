#include "number_object.hpp"
#include "arithmetic/integer/division.hpp"
#include <radix/arithmetic/big_int.hpp>

namespace py = pybind11;
namespace {
using namespace binding::numbers;
using radix::arithmetic::BigInt;
using Integer = Number<BigInt>;

// The binary conversion also works above Python's decimal digit limit.
BigInt from_python(PyObject* input) {
    int overflow = 0;
    const auto small = PyLong_AsLongLongAndOverflow(input, &overflow);
    if (!overflow) {
        if (small == -1 && PyErr_Occurred()) throw py::error_already_set();
        return BigInt(small);
    }
    const auto value = py::reinterpret_steal<py::object>(PyNumber_Index(input));
    if (!value) throw py::error_already_set();
    const auto bits = value.attr("bit_length")().cast<std::size_t>();
    if (bits == 64 && overflow > 0) return BigInt(PyLong_AsUnsignedLongLong(value.ptr()));
    const auto magnitude = overflow > 0 ? value : py::reinterpret_steal<py::object>(PyNumber_Absolute(value.ptr()));
    if (!magnitude) throw py::error_already_set();
    const auto bytes = magnitude.attr("to_bytes")((bits + 7) / 8, "little");
    return BigInt::from_bytes({PyBytes_AS_STRING(bytes.ptr()),
                               static_cast<std::size_t>(PyBytes_GET_SIZE(bytes.ptr()))}, overflow < 0);
}

PyObject* to_python(PyObject* self) {
    return checked([&] {
        const auto& n = Integer::get(self);
        if (const auto x = n.to_integer<std::int64_t>()) return PyLong_FromLongLong(*x);
        if (const auto x = n.to_integer<std::uint64_t>()) return PyLong_FromUnsignedLongLong(*x);
        auto value = py::handle(reinterpret_cast<PyObject*>(&PyLong_Type))
                         .attr("from_bytes")(py::bytes(n.magnitude_bytes()), "little");
        if (n.negative()) value = value.attr("__neg__")();
        return value.release().ptr();
    });
}

PyObject* integer_new(PyTypeObject* cls, PyObject* args, PyObject* kwargs) {
    static const char* keys[]{"value", nullptr};
    PyObject* x = nullptr;
    if (!kwargs && PyTuple_GET_SIZE(args) == 1)
        x = PyTuple_GET_ITEM(args, 0);
    else if (!PyArg_ParseTupleAndKeywords(args, kwargs, "|O:BigInt", const_cast<char**>(keys), &x))
        return nullptr;
    return checked([&]() -> PyObject* {
        if (!x) return Integer::make({}, cls);
        if (Integer::check(x)) return Integer::make(Integer::get(x), cls);
        if (PyLong_Check(x)) return Integer::make(from_python(x), cls);
        if (PyIndex_Check(x)) {
            auto value = py::reinterpret_steal<py::object>(PyNumber_Index(x));
            if (!value) return nullptr;
            return Integer::make(from_python(value.ptr()), cls);
        }
        // Borrow the input only for parsing, while holding the GIL.
        // Include its length so an embedded NUL cannot truncate a value.
        const char* data;
        Py_ssize_t size;
        if (PyUnicode_Check(x)) {
            data = PyUnicode_AsUTF8AndSize(x, &size);
            if (!data) return nullptr;
        } else if (PyBytes_Check(x)) {
            data = PyBytes_AS_STRING(x);
            size = PyBytes_GET_SIZE(x);
        } else if (PyByteArray_Check(x)) {
            data = PyByteArray_AS_STRING(x);
            size = PyByteArray_GET_SIZE(x);
        } else {
            PyErr_SetString(PyExc_TypeError, "BigInt requires an integer or decimal digits");
            return nullptr;
        }
        const std::string_view text(data, static_cast<std::size_t>(size));
        if (cls == &Integer::type) return Integer::make_result([&] { return BigInt(text); });
        return Integer::make(BigInt(text), cls);
    });
}

// Preserve the original operand order when CPython invokes a reflected slot.
template<class Fn>
PyObject* with_integers(PyObject* a, PyObject* b, Fn fn) {
    return checked([&]() -> PyObject* {
        if (Py_IS_TYPE(a, &Integer::type) && Py_IS_TYPE(b, &Integer::type))
            return fn(Integer::get(a), Integer::get(b));
        if (Integer::check(a)) {
            if (Integer::check(b)) return fn(Integer::get(a), Integer::get(b));
            if (PyLong_Check(b)) return fn(Integer::get(a), from_python(b));
        } else if (PyLong_Check(a) && Integer::check(b)) {
            return fn(from_python(a), Integer::get(b));
        }
        Py_RETURN_NOTIMPLEMENTED;
    });
}

enum class Arithmetic { add, subtract, multiply, quotient, remainder, both };

template<Arithmetic Op>
PyObject* integer_binary(PyObject* left, PyObject* right) {
    return with_integers(left, right, [](const BigInt& a, const BigInt& b) -> PyObject* {
        if constexpr (Op == Arithmetic::add) return Integer::make_result([&] { return a + b; });
        else if constexpr (Op == Arithmetic::subtract) return Integer::make_result([&] { return a - b; });
        else if constexpr (Op == Arithmetic::multiply) return Integer::make_result([&] { return a * b; });
        else {
            auto [q, r] = radix::arithmetic::detail::IntegerDivision::floor(
                a, b, Op != Arithmetic::remainder, Op != Arithmetic::quotient);
            if constexpr (Op == Arithmetic::quotient) return Integer::make(std::move(q));
            if constexpr (Op == Arithmetic::remainder) return Integer::make(std::move(r));
            auto first = py::reinterpret_steal<py::object>(Integer::make(std::move(q)));
            if (!first) return nullptr;
            auto last = py::reinterpret_steal<py::object>(Integer::make(std::move(r)));
            if (!last) return nullptr;
            return PyTuple_Pack(2, first.ptr(), last.ptr());
        }
    });
}

template<bool Left>
PyObject* integer_shift(PyObject* value, PyObject* count) {
    return with_integers(value, count, [](const BigInt& x, const BigInt& b) -> PyObject* {
        if (b.negative()) throw std::invalid_argument("negative shift count");
        if (x.is_zero() || b.is_zero()) return Integer::make(x);
        const auto n = b.to_integer<std::int64_t>();
        if constexpr (Left) {
            if (!n) throw std::overflow_error("shift count is too large");
            return Integer::make_result([&] { return x << *n; });
        } else {
            if (!n) return Integer::make(x.negative() ? -1 : 0);
            return Integer::make_result([&] { return x >> *n; });
        }
    });
}

PyObject* bit_length(PyObject* self, PyObject*) {
    return PyLong_FromSize_t(Integer::get(self).bit_length());
}

void bind_integer(py::module_ m) {
    static PyMethodDef methods[] = {
        {"bit_length", bit_length, METH_NOARGS, "bit_length($self, /)\n--\n\nNumber of bits in the magnitude."},
        {"__getnewargs__", [](PyObject* x, PyObject*) -> PyObject* {
            auto value = py::reinterpret_steal<py::object>(to_python(x));
            return value ? PyTuple_Pack(1, value.ptr()) : nullptr;
        }, METH_NOARGS, nullptr},
        {nullptr, nullptr, 0, nullptr}};
    auto& type = Integer::type;
    type.tp_methods = methods;
    type.tp_new = integer_new;
    type.tp_str = [](PyObject* x) {
        return checked([&] { return PyUnicode_FromString(Integer::get(x).to_string().c_str()); });
    };
    type.tp_repr = [](PyObject* x) {
        return checked([&] { return PyUnicode_FromFormat("BigInt('%s')", Integer::get(x).to_string().c_str()); });
    };
    type.tp_richcompare = [](PyObject* x, PyObject* y, int op) {
        if (Py_IS_TYPE(x, &Integer::type) && Py_IS_TYPE(y, &Integer::type))
            return compare(Integer::get(x), Integer::get(y), op);
        return with_integers(x, y, [op](const BigInt& a, const BigInt& b) { return compare(a, b, op); });
    };
    auto& n = Integer::slots;
    n.nb_bool = [](PyObject* x) -> int { return !Integer::get(x).is_zero(); };
    n.nb_index = n.nb_int = to_python;
    n.nb_positive = [](PyObject* x) { return Py_NewRef(x); };
    n.nb_negative = [](PyObject* x) { return checked([&] { return Integer::make(-Integer::get(x)); }); };
    n.nb_absolute = [](PyObject* x) {
        if (!Integer::get(x).negative()) return Py_NewRef(x);
        return checked([&] {
            return Integer::make(-Integer::get(x));
        });
    };
    n.nb_add = integer_binary<Arithmetic::add>;
    n.nb_subtract = integer_binary<Arithmetic::subtract>;
    n.nb_multiply = integer_binary<Arithmetic::multiply>;
    n.nb_lshift = integer_shift<true>;
    n.nb_rshift = integer_shift<false>;
    n.nb_divmod = integer_binary<Arithmetic::both>;
    n.nb_floor_divide = integer_binary<Arithmetic::quotient>;
    n.nb_remainder = integer_binary<Arithmetic::remainder>;
    Integer::publish(m, "BigInt", "radix.arithmetic.BigInt",
                     "BigInt(value=0)\n--\n\nCreate a signed arbitrary-precision integer from an integer or decimal digits.");
}
}  // namespace

void bind_fixed_point(py::module_ m);

void bind_numbers(py::module_ m) {
    binding::numbers::zero_division =
        py::register_local_exception<radix::DivisionByZero>(m, "DivisionByZero", PyExc_ZeroDivisionError).ptr();
    bind_integer(m);
    bind_fixed_point(m);
}
