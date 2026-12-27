#include "number_object.hpp"
#include <radix/arithmetic/fixed_point.hpp>
#include <functional>

namespace py = pybind11;
namespace {
using namespace binding::numbers;
using radix::arithmetic::FixedPoint;
using Fixed = Number<FixedPoint>;

PyObject* fixed_new(PyTypeObject* cls, PyObject* args, PyObject* kwargs) {
    static const char* keys[]{"value", "fractional_bits", nullptr};
    double value;
    int bits = 16;
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "d|i:FixedPoint", const_cast<char**>(keys),
                                     &value, &bits)) return nullptr;
    return checked([&] { return Fixed::make(FixedPoint(value, bits), cls); });
}

PyObject* from_raw(PyObject*, PyObject* args, PyObject* kwargs) {
    static const char* keys[]{"raw", "fractional_bits", nullptr};
    long long value;
    int bits = 16;
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "L|i:from_raw", const_cast<char**>(keys),
                                     &value, &bits)) return nullptr;
    return checked([&] { return Fixed::make(FixedPoint::from_raw(value, bits)); });
}

PyObject* from_ratio(PyObject*, PyObject* args, PyObject* kwargs) {
    static const char* keys[]{"numerator", "denominator", "fractional_bits", nullptr};
    int a, b, bits = 16;
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "ii|i:from_ratio", const_cast<char**>(keys),
                                     &a, &b, &bits)) return nullptr;
    return checked([&] { return Fixed::make(FixedPoint::from_ratio(a, b, bits)); });
}

PyObject* rescale(PyObject* self, PyObject* args, PyObject* kwargs) {
    static const char* keys[]{"fractional_bits", nullptr};
    int bits;
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "i:rescale", const_cast<char**>(keys), &bits))
        return nullptr;
    return checked([&] { return Fixed::make(Fixed::get(self).rescale(bits)); });
}

template<class Fn>
PyObject* binary(PyObject* a, PyObject* b) {
    if (!Fixed::check(a) || !Fixed::check(b)) Py_RETURN_NOTIMPLEMENTED;
    return checked([&] { return Fixed::make(Fn{}(Fixed::get(a), Fixed::get(b))); });
}

PyObject* raw(PyObject* self, void*) { return PyLong_FromLong(Fixed::get(self).raw()); }
PyObject* bits(PyObject* self, void*) { return PyLong_FromLong(Fixed::get(self).fractional_bits()); }
}  // namespace

void bind_fixed_point(py::module_ m) {
    constexpr auto named = METH_VARARGS | METH_KEYWORDS;
    static PyMethodDef methods[] = {
        {"from_raw", reinterpret_cast<PyCFunction>(from_raw), named | METH_STATIC,
         "from_raw(raw, fractional_bits=16)\n--\n\nConstruct from a signed 32-bit storage value."},
        {"from_ratio", reinterpret_cast<PyCFunction>(from_ratio), named | METH_STATIC,
         "from_ratio(numerator, denominator, fractional_bits=16)\n--\n\nRound an integer ratio, ties away from zero."},
        {"rescale", reinterpret_cast<PyCFunction>(rescale), named,
         "rescale($self, /, fractional_bits)\n--\n\nChange the binary scale, rounding ties away from zero."},
        {"__getnewargs__", [](PyObject* x, PyObject*) -> PyObject* {
            const auto& f = Fixed::get(x);
            // Every 32-bit integer times a power of two is exact in binary64.
            return Py_BuildValue("(di)", f.to_double(), f.fractional_bits());
        }, METH_NOARGS, nullptr},
        {nullptr, nullptr, 0, nullptr}};
    static PyGetSetDef fields[] = {
        {"raw", raw, nullptr, nullptr, nullptr},
        {"fractional_bits", bits, nullptr, nullptr, nullptr},
        {nullptr, nullptr, nullptr, nullptr, nullptr}};
    auto& type = Fixed::type;
    type.tp_methods = methods;
    type.tp_getset = fields;
    type.tp_new = fixed_new;
    type.tp_repr = [](PyObject* x) {
        const auto& value = Fixed::get(x);
        return PyUnicode_FromFormat("FixedPoint.from_raw(%d, %d)", value.raw(), value.fractional_bits());
    };
    type.tp_richcompare = [](PyObject* x, PyObject* y, int op) -> PyObject* {
        if (!Fixed::check(x) || !Fixed::check(y)) Py_RETURN_NOTIMPLEMENTED;
        return compare(Fixed::get(x), Fixed::get(y), op);
    };
    auto& n = Fixed::slots;
    n.nb_float = [](PyObject* x) { return PyFloat_FromDouble(Fixed::get(x).to_double()); };
    n.nb_bool = [](PyObject* x) -> int { return Fixed::get(x).raw() != 0; };
    n.nb_positive = [](PyObject* x) { return Py_NewRef(x); };
    n.nb_absolute = [](PyObject* x) {
        if (Fixed::get(x).raw() >= 0) return Py_NewRef(x);
        return checked([&] { return Fixed::make(-Fixed::get(x)); });
    };
    n.nb_negative = [](PyObject* x) { return checked([&] { return Fixed::make(-Fixed::get(x)); }); };
    n.nb_add = binary<std::plus<>>;
    n.nb_subtract = binary<std::minus<>>;
    n.nb_multiply = binary<std::multiplies<>>;
    n.nb_true_divide = binary<std::divides<>>;
    Fixed::publish(m, "FixedPoint", "radix.arithmetic.FixedPoint",
                   "FixedPoint(value, fractional_bits=16)\n--\n\nCreate a signed fixed-point value with a binary scale.");
}
