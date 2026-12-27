#include <radix/elementary.hpp>
#include "paired.hpp"
#include "scale.hpp"

void bind_elementary(py::module_ m) {
    using namespace radix;
    binding::bind_scale<false>(m);
    binding::bind_scale<true>(m);
    binding::bind_pair<1>(
        m, "sincos",
        [](auto x) noexcept(noexcept(radix::elementary::sincos(x))) { return elementary::sincos(x); },
        [](auto... args) { elementary::sincos_into(args...); });
    binding::bind_pair<1>(
        m, "modf", [](auto x) noexcept(noexcept(radix::elementary::modf(x))) { return elementary::modf(x); },
        [](auto... args) { elementary::modf_into(args...); });
    binding::bind_pair<1, true>(
        m, "frexp",
        [](auto x) noexcept(noexcept(radix::elementary::frexp(x))) { return elementary::frexp(x); },
        [](auto... args) { elementary::frexp_into(args...); });
    RADIX_BIND_KERNEL(unary, elementary, sqrt, true);
    RADIX_BIND_KERNEL(unary, elementary, exp, false);
    RADIX_BIND_KERNEL(unary, elementary, expm1, false);
    RADIX_BIND_KERNEL(unary, elementary, exp2, false);
    RADIX_BIND_KERNEL(unary, elementary, log, false);
    RADIX_BIND_KERNEL(unary, elementary, log1p, false);
    RADIX_BIND_KERNEL(unary, elementary, log2, false);
    RADIX_BIND_KERNEL(unary, elementary, log10, false);
    RADIX_BIND_KERNEL(unary, elementary, sin, false);
    RADIX_BIND_KERNEL(unary, elementary, cos, false);
    RADIX_BIND_KERNEL(unary, elementary, tan, false);
    RADIX_BIND_KERNEL(unary, elementary, asin, false);
    RADIX_BIND_KERNEL(unary, elementary, acos, false);
    RADIX_BIND_KERNEL(unary, elementary, atan, false);
    RADIX_BIND_KERNEL(binary, elementary, pow, false);
    RADIX_BIND_KERNEL(binary, elementary, atan2, false);
    RADIX_BIND_KERNEL(unary, elementary, sinh, false);
    RADIX_BIND_KERNEL(unary, elementary, cosh, false);
    RADIX_BIND_KERNEL(unary, elementary, tanh, false);
    RADIX_BIND_KERNEL(unary, elementary, asinh, false);
    RADIX_BIND_KERNEL(unary, elementary, acosh, false);
    RADIX_BIND_KERNEL(unary, elementary, atanh, false);
    RADIX_BIND_KERNEL(unary, elementary, cbrt, false);
    RADIX_BIND_KERNEL(unary, elementary, sinpi, false);
    RADIX_BIND_KERNEL(unary, elementary, cospi, false);
    RADIX_BIND_KERNEL(binary, elementary, hypot, false);
}
