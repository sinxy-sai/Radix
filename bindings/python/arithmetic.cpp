#include <radix/arithmetic.hpp>
#include "elementwise.hpp"

void bind_numbers(py::module_ m);

void bind_arithmetic(py::module_ m) {
    bind_numbers(m);
    using namespace radix;
    binding::unary<arithmetic::abs<float>, arithmetic::abs<double>, true>(m, "abs", arithmetic::abs<double>);
    binding::unary_into<arithmetic::abs_into<float>, arithmetic::abs_into<double>>(m, "abs_into");
    binding::unary<arithmetic::trunc<float>, arithmetic::trunc<double>, true>(m, "trunc", arithmetic::trunc<double>);
    binding::unary_into<arithmetic::trunc_into<float>, arithmetic::trunc_into<double>>(m, "trunc_into");
    binding::unary<arithmetic::floor<float>, arithmetic::floor<double>, true>(m, "floor", arithmetic::floor<double>);
    binding::unary_into<arithmetic::floor_into<float>, arithmetic::floor_into<double>>(m, "floor_into");
    binding::unary<arithmetic::ceil<float>, arithmetic::ceil<double>, true>(m, "ceil", arithmetic::ceil<double>);
    binding::unary_into<arithmetic::ceil_into<float>, arithmetic::ceil_into<double>>(m, "ceil_into");
    binding::unary<arithmetic::round<float>, arithmetic::round<double>, true>(m, "round", arithmetic::round<double>);
    binding::unary_into<arithmetic::round_into<float>, arithmetic::round_into<double>>(m, "round_into");
    binding::binary<arithmetic::add<float>, arithmetic::add<double>, true>(m, "add", arithmetic::add<double>);
    binding::binary_into<arithmetic::add_into<float>, arithmetic::add_into<double>>(m, "add_into");
    binding::binary<arithmetic::subtract<float>, arithmetic::subtract<double>, true>(m, "subtract", arithmetic::subtract<double>);
    binding::binary_into<arithmetic::subtract_into<float>, arithmetic::subtract_into<double>>(m, "subtract_into");
    binding::binary<arithmetic::multiply<float>, arithmetic::multiply<double>, true>(m, "multiply", arithmetic::multiply<double>);
    binding::binary_into<arithmetic::multiply_into<float>, arithmetic::multiply_into<double>>(m, "multiply_into");
    binding::binary<arithmetic::divide<float>, arithmetic::divide<double>, true>(m, "divide", arithmetic::divide<double>);
    binding::binary_into<arithmetic::divide_into<float>, arithmetic::divide_into<double>>(m, "divide_into");
    binding::binary<arithmetic::fmod<float>, arithmetic::fmod<double>>(m, "fmod", arithmetic::fmod<double>);
    binding::binary_into<arithmetic::fmod_into<float>, arithmetic::fmod_into<double>>(m, "fmod_into");
    m.def("multiply_add_into", [](py::handle a, py::handle b, py::handle c, py::handle out) {
        return binding::ready<float>(a)
            ? binding::into<float>(arithmetic::multiply_add_into<float>, out, a, b, c)
            : binding::into<double>(arithmetic::multiply_add_into<double>, out, a, b, c);
    });
}
