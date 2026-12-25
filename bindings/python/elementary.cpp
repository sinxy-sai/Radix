#include <radix/elementary.hpp>
#include "elementwise.hpp"

void bind_elementary(py::module_ m) {
    using namespace radix;
    binding::unary<elementary::sqrt<float>, elementary::sqrt<double>, true>(m, "sqrt", elementary::sqrt<double>);
    binding::unary_into<elementary::sqrt_into<float>, elementary::sqrt_into<double>>(m, "sqrt_into");
    binding::unary<elementary::exp<float>, elementary::exp<double>>(m, "exp", elementary::exp<double>);
    binding::unary_into<elementary::exp_into<float>, elementary::exp_into<double>>(m, "exp_into");
    binding::unary<elementary::expm1<float>, elementary::expm1<double>>(m, "expm1", elementary::expm1<double>);
    binding::unary_into<elementary::expm1_into<float>, elementary::expm1_into<double>>(m, "expm1_into");
    binding::unary<elementary::exp2<float>, elementary::exp2<double>>(m, "exp2", elementary::exp2<double>);
    binding::unary_into<elementary::exp2_into<float>, elementary::exp2_into<double>>(m, "exp2_into");
    binding::unary<elementary::log<float>, elementary::log<double>>(m, "log", elementary::log<double>);
    binding::unary_into<elementary::log_into<float>, elementary::log_into<double>>(m, "log_into");
    binding::unary<elementary::log1p<float>, elementary::log1p<double>>(m, "log1p", elementary::log1p<double>);
    binding::unary_into<elementary::log1p_into<float>, elementary::log1p_into<double>>(m, "log1p_into");
    binding::unary<elementary::log2<float>, elementary::log2<double>>(m, "log2", elementary::log2<double>);
    binding::unary_into<elementary::log2_into<float>, elementary::log2_into<double>>(m, "log2_into");
    binding::unary<elementary::log10<float>, elementary::log10<double>>(m, "log10", elementary::log10<double>);
    binding::unary_into<elementary::log10_into<float>, elementary::log10_into<double>>(m, "log10_into");
    binding::unary<elementary::sin<float>, elementary::sin<double>>(m, "sin", elementary::sin<double>);
    binding::unary_into<elementary::sin_into<float>, elementary::sin_into<double>>(m, "sin_into");
    binding::unary<elementary::cos<float>, elementary::cos<double>>(m, "cos", elementary::cos<double>);
    binding::unary_into<elementary::cos_into<float>, elementary::cos_into<double>>(m, "cos_into");
    binding::unary<elementary::tan<float>, elementary::tan<double>>(m, "tan", elementary::tan<double>);
    binding::unary_into<elementary::tan_into<float>, elementary::tan_into<double>>(m, "tan_into");
    binding::unary<elementary::asin<float>, elementary::asin<double>>(m, "asin", elementary::asin<double>);
    binding::unary_into<elementary::asin_into<float>, elementary::asin_into<double>>(m, "asin_into");
    binding::unary<elementary::acos<float>, elementary::acos<double>>(m, "acos", elementary::acos<double>);
    binding::unary_into<elementary::acos_into<float>, elementary::acos_into<double>>(m, "acos_into");
    binding::unary<elementary::atan<float>, elementary::atan<double>>(m, "atan", elementary::atan<double>);
    binding::unary_into<elementary::atan_into<float>, elementary::atan_into<double>>(m, "atan_into");
    binding::binary<elementary::pow<float>, elementary::pow<double>>(m, "pow", elementary::pow<double>);
    binding::binary_into<elementary::pow_into<float>, elementary::pow_into<double>>(m, "pow_into");
    binding::binary<elementary::atan2<float>, elementary::atan2<double>>(m, "atan2", elementary::atan2<double>);
    binding::binary_into<elementary::atan2_into<float>, elementary::atan2_into<double>>(m, "atan2_into");
}
