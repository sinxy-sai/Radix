#include <radix/elementary.hpp>
#include "elementwise.hpp"

void bind_elementary(py::module_ m) {
    using namespace radix;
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
}
