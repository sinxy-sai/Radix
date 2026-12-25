#include "number_object.hpp"
#include "arithmetic/integer_division.hpp"
#include <radix/arithmetic.hpp>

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
    const auto value = py::reinterpret_steal<py::object>(PyNumber_Long(input));
    if (!value) throw py::error_already_set();
    const auto bits = value.attr("bit_length")().cast<std::size_t>();
    const auto bytes = value.attr("__abs__")().attr("to_bytes")((bits + 7) / 8, "little");
    return BigInt::from_bytes(bytes.cast<std::string>(), overflow < 0);
}

PyObject* to_python(PyObject* self) {
    return checked([&] {
        const auto& n = Integer::get(self);
        auto value = py::type::of(py::int_(0)).attr("from_bytes")(py::bytes(n.magnitude_bytes()), "little");
        if (n.negative()) value = value.attr("__neg__")();
        return value.release().ptr();
    });
}

PyObject* integer_new(PyTypeObject* cls, PyObject* args, PyObject* kwargs) {
    static const char* keys[]{"value", nullptr};
    PyObject* x = nullptr;
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "|O:BigInt", const_cast<char**>(keys), &x))
        return nullptr;
    return checked([&]() -> PyObject* {
        if (!x) return Integer::make({}, cls);
        if (Integer::check(x)) return Integer::make(Integer::get(x), cls);
        if (PyLong_Check(x)) return Integer::make(from_python(x), cls);
        if (PyUnicode_Check(x) || PyBytes_Check(x) || PyByteArray_Check(x))
            return Integer::make(BigInt(py::cast<std::string>(py::handle(x))), cls);
        PyErr_SetString(PyExc_TypeError, "BigInt requires an integer or decimal digits");
        return nullptr;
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

PyObject* bit_length(PyObject* self, PyObject*) {
    return PyLong_FromSize_t(Integer::get(self).bit_length());
}

void bind_integer(py::module_ m) {
    static PyMethodDef methods[] = {
        {"bit_length", bit_length, METH_NOARGS, "Number of bits in the magnitude."},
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
    n.nb_negative = [](PyObject* x) { return checked([&] { return Integer::make(-Integer::get(x)); }); };
    n.nb_absolute = [](PyObject* x) {
        return checked([&] {
            const auto& a = Integer::get(x);
            return Integer::make(a.negative() ? -a : a);
        });
    };
    n.nb_add = integer_binary<Arithmetic::add>;
    n.nb_subtract = integer_binary<Arithmetic::subtract>;
    n.nb_multiply = integer_binary<Arithmetic::multiply>;
    n.nb_divmod = integer_binary<Arithmetic::both>;
    n.nb_floor_divide = integer_binary<Arithmetic::quotient>;
    n.nb_remainder = integer_binary<Arithmetic::remainder>;
    Integer::publish(m, "BigInt", "radix._core.arithmetic.BigInt");
}
}  // namespace

void bind_fixed_point(py::module_ m);

void bind_numbers(py::module_ m) {
    binding::numbers::zero_division =
        py::register_local_exception<radix::DivisionByZero>(m, "DivisionByZero", PyExc_ZeroDivisionError).ptr();
    bind_integer(m);
    bind_fixed_point(m);
}
