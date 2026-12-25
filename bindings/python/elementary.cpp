#include <radix/elementary.hpp>
#include "elementwise.hpp"

void bind_elementary(py::module_ m) {
    using namespace radix;
    binding::unary<elementary::sqrt<float>, elementary::sqrt<double>, true>(m, "sqrt", elementary::sqrt<double>);
    binding::unary<elementary::exp<float>, elementary::exp<double>>(m, "exp", elementary::exp<double>);
    binding::unary<elementary::expm1<float>, elementary::expm1<double>>(m, "expm1", elementary::expm1<double>);
    binding::unary<elementary::exp2<float>, elementary::exp2<double>>(m, "exp2", elementary::exp2<double>);
    binding::unary<elementary::log<float>, elementary::log<double>>(m, "log", elementary::log<double>);
    binding::unary<elementary::log1p<float>, elementary::log1p<double>>(m, "log1p", elementary::log1p<double>);
    binding::unary<elementary::log2<float>, elementary::log2<double>>(m, "log2", elementary::log2<double>);
    binding::unary<elementary::log10<float>, elementary::log10<double>>(m, "log10", elementary::log10<double>);
    binding::unary<elementary::sin<float>, elementary::sin<double>>(m, "sin", elementary::sin<double>);
    binding::unary<elementary::cos<float>, elementary::cos<double>>(m, "cos", elementary::cos<double>);
    binding::unary<elementary::tan<float>, elementary::tan<double>>(m, "tan", elementary::tan<double>);
    binding::unary<elementary::asin<float>, elementary::asin<double>>(m, "asin", elementary::asin<double>);
    binding::unary<elementary::acos<float>, elementary::acos<double>>(m, "acos", elementary::acos<double>);
    binding::unary<elementary::atan<float>, elementary::atan<double>>(m, "atan", elementary::atan<double>);
    binding::binary<elementary::pow<float>, elementary::pow<double>>(m, "pow", elementary::pow<double>);
    binding::binary<elementary::atan2<float>, elementary::atan2<double>>(m, "atan2", elementary::atan2<double>);
}
