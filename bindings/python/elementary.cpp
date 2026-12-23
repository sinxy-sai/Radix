#include <radix/elementary.hpp>
#include "elementwise.hpp"

void bind_elementary(py::module_ m) {
    using namespace radix;
    binding::unary(m, "sqrt", elementary::sqrt<double>, elementary::sqrt<float>, elementary::sqrt<double>);
    binding::unary(m, "exp", elementary::exp<double>, elementary::exp<float>, elementary::exp<double>);
    binding::unary(m, "expm1", elementary::expm1<double>, elementary::expm1<float>, elementary::expm1<double>);
    binding::unary(m, "exp2", elementary::exp2<double>, elementary::exp2<float>, elementary::exp2<double>);
    binding::unary(m, "log", elementary::log<double>, elementary::log<float>, elementary::log<double>);
    binding::unary(m, "log1p", elementary::log1p<double>, elementary::log1p<float>, elementary::log1p<double>);
    binding::unary(m, "log2", elementary::log2<double>, elementary::log2<float>, elementary::log2<double>);
    binding::unary(m, "log10", elementary::log10<double>, elementary::log10<float>, elementary::log10<double>);
    binding::unary(m, "sin", elementary::sin<double>, elementary::sin<float>, elementary::sin<double>);
    binding::unary(m, "cos", elementary::cos<double>, elementary::cos<float>, elementary::cos<double>);
    binding::unary(m, "tan", elementary::tan<double>, elementary::tan<float>, elementary::tan<double>);
    binding::unary(m, "asin", elementary::asin<double>, elementary::asin<float>, elementary::asin<double>);
    binding::unary(m, "acos", elementary::acos<double>, elementary::acos<float>, elementary::acos<double>);
    binding::unary(m, "atan", elementary::atan<double>, elementary::atan<float>, elementary::atan<double>);
    binding::binary(m, "pow", elementary::pow<double>, elementary::pow<float>, elementary::pow<double>);
    binding::binary(m, "atan2", elementary::atan2<double>, elementary::atan2<float>, elementary::atan2<double>);
}
