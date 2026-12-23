#include <radix/arithmetic.hpp>
#include <pybind11/operators.h>
#include <pybind11/pybind11.h>

namespace py = pybind11;
namespace {
using radix::arithmetic::BigInt;
using radix::arithmetic::FixedPoint;

// Transfer Python integers in binary. No floating-point or decimal conversion.
BigInt from_python(const py::int_& value) {
    const auto bits = value.attr("bit_length")().cast<std::size_t>();
    const auto bytes = value.attr("__abs__")().attr("to_bytes")((bits + 7) / 8, "little");
    return BigInt::from_bytes(bytes.cast<std::string>(), value.attr("__lt__")(0).cast<bool>());
}

py::object to_python(const BigInt& n) {
    const auto value = py::type::of(py::int_(0)).attr("from_bytes")(py::bytes(n.magnitude_bytes()), "little");
    return n.negative() ? value.attr("__neg__")() : value;
}

std::pair<BigInt, BigInt> floor_divmod(const BigInt& a, const BigInt& b) {
    auto result = a.divmod(b);
    auto& [q, r] = result;
    if (!r.is_zero() && a.negative() != b.negative()) {
        q = q - 1;
        r = r + b;
    }
    return result;
}
}  // namespace

void bind_numbers(py::module_ m) {
    py::register_local_exception<radix::DivisionByZero>(m, "DivisionByZero", PyExc_ZeroDivisionError);
    py::class_<BigInt>(m, "BigInt")
        .def(py::init<>())
        .def(py::init<const BigInt&>())
        .def(py::init(&from_python), py::arg("value").noconvert())
        .def(py::init<std::string_view>(), py::arg("value"))
        .def("__int__", &to_python)
        .def("__index__", &to_python)
        .def("__bool__", [](const BigInt& a) { return !a.is_zero(); })
        .def("__str__", &BigInt::to_string)
        .def("__repr__", [](const BigInt& a) { return "BigInt('" + a.to_string() + "')"; })
        .def("bit_length", &BigInt::bit_length)
        .def(-py::self)
        .def("__abs__", [](const BigInt& a) { return a.negative() ? -a : a; })
        .def(py::self + py::self)
        .def(py::self - py::self)
        .def(py::self * py::self)
        .def("__radd__", [](const BigInt& a, const BigInt& b) { return b + a; }, py::is_operator())
        .def("__rsub__", [](const BigInt& a, const BigInt& b) { return b - a; }, py::is_operator())
        .def("__rmul__", [](const BigInt& a, const BigInt& b) { return b * a; }, py::is_operator())
        .def("__divmod__", &floor_divmod, py::is_operator())
        .def("__rdivmod__", [](const BigInt& a, const BigInt& b) { return floor_divmod(b, a); }, py::is_operator())
        .def("__floordiv__", [](const BigInt& a, const BigInt& b) { return floor_divmod(a, b).first; }, py::is_operator())
        .def("__rfloordiv__", [](const BigInt& a, const BigInt& b) { return floor_divmod(b, a).first; }, py::is_operator())
        .def("__mod__", [](const BigInt& a, const BigInt& b) { return floor_divmod(a, b).second; }, py::is_operator())
        .def("__rmod__", [](const BigInt& a, const BigInt& b) { return floor_divmod(b, a).second; }, py::is_operator())
        .def(py::self == py::self).def(py::self != py::self)
        .def(py::self < py::self).def(py::self <= py::self)
        .def(py::self > py::self).def(py::self >= py::self);
    py::implicitly_convertible<py::int_, BigInt>();

    py::class_<FixedPoint>(m, "FixedPoint")
        .def(py::init<double, int>(), py::arg("value"), py::arg("fractional_bits") = 16)
        .def_static("from_raw", &FixedPoint::from_raw, py::arg("raw"), py::arg("fractional_bits") = 16)
        .def_static("from_ratio", &FixedPoint::from_ratio, py::arg("numerator"),
                    py::arg("denominator"), py::arg("fractional_bits") = 16)
        .def_property_readonly("raw", &FixedPoint::raw)
        .def_property_readonly("fractional_bits", &FixedPoint::fractional_bits)
        .def("rescale", &FixedPoint::rescale, py::arg("fractional_bits"))
        .def("__float__", &FixedPoint::to_double)
        .def("__bool__", [](FixedPoint x) { return x.raw() != 0; })
        .def("__repr__", [](FixedPoint x) {
            return "FixedPoint.from_raw(" + std::to_string(x.raw()) + ", " +
                   std::to_string(x.fractional_bits()) + ")";
        })
        .def(-py::self)
        .def(py::self + py::self).def(py::self - py::self)
        .def(py::self * py::self).def(py::self / py::self)
        .def(py::self == py::self).def(py::self != py::self)
        .def(py::self < py::self).def(py::self <= py::self)
        .def(py::self > py::self).def(py::self >= py::self);
}
