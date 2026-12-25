#include <radix/arithmetic.hpp>
#include "elementwise.hpp"

void bind_numbers(py::module_ m);

void bind_arithmetic(py::module_ m) {
    bind_numbers(m);
    using namespace radix;
    binding::unary<arithmetic::abs<float>, arithmetic::abs<double>, true>(m, "abs", arithmetic::abs<double>);
    binding::unary<arithmetic::trunc<float>, arithmetic::trunc<double>, true>(m, "trunc", arithmetic::trunc<double>);
    binding::unary<arithmetic::floor<float>, arithmetic::floor<double>, true>(m, "floor", arithmetic::floor<double>);
    binding::unary<arithmetic::ceil<float>, arithmetic::ceil<double>, true>(m, "ceil", arithmetic::ceil<double>);
    binding::unary<arithmetic::round<float>, arithmetic::round<double>, true>(m, "round", arithmetic::round<double>);
    binding::binary<arithmetic::add<float>, arithmetic::add<double>, true>(m, "add", arithmetic::add<double>);
    binding::binary<arithmetic::subtract<float>, arithmetic::subtract<double>, true>(m, "subtract", arithmetic::subtract<double>);
    binding::binary<arithmetic::multiply<float>, arithmetic::multiply<double>, true>(m, "multiply", arithmetic::multiply<double>);
    binding::binary<arithmetic::divide<float>, arithmetic::divide<double>, true>(m, "divide", arithmetic::divide<double>);
    binding::binary<arithmetic::fmod<float>, arithmetic::fmod<double>>(m, "fmod", arithmetic::fmod<double>);
}
