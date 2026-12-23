#include <radix/arithmetic.hpp>
#include "elementwise.hpp"

void bind_numbers(py::module_ m);

void bind_arithmetic(py::module_ m) {
    bind_numbers(m);
    using namespace radix;
    binding::unary(m, "abs", arithmetic::abs<double>, arithmetic::abs<float>, arithmetic::abs<double>);
    binding::unary(m, "trunc", arithmetic::trunc<double>, arithmetic::trunc<float>, arithmetic::trunc<double>);
    binding::unary(m, "floor", arithmetic::floor<double>, arithmetic::floor<float>, arithmetic::floor<double>);
    binding::unary(m, "ceil", arithmetic::ceil<double>, arithmetic::ceil<float>, arithmetic::ceil<double>);
    binding::unary(m, "round", arithmetic::round<double>, arithmetic::round<float>, arithmetic::round<double>);
    binding::binary(m, "add", arithmetic::add<double>, arithmetic::add<float>, arithmetic::add<double>);
    binding::binary(m, "subtract", arithmetic::subtract<double>, arithmetic::subtract<float>, arithmetic::subtract<double>);
    binding::binary(m, "multiply", arithmetic::multiply<double>, arithmetic::multiply<float>, arithmetic::multiply<double>);
    binding::binary(m, "divide", arithmetic::divide<double>, arithmetic::divide<float>, arithmetic::divide<double>);
    binding::binary(m, "fmod", arithmetic::fmod<double>, arithmetic::fmod<float>, arithmetic::fmod<double>);
}
