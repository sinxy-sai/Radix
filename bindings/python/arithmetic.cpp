#include <radix/arithmetic.hpp>
#include "paired.hpp"

void bind_numbers(py::module_ m);
void bind_predicates(py::module_ m);

void bind_arithmetic(py::module_ m) {
    bind_numbers(m);
    bind_predicates(m);
    using namespace radix;
    binding::bind_pair<2>(
        m, "divmod",
        [](auto x, auto y) noexcept(noexcept(radix::arithmetic::divmod(x, y))) {
            return arithmetic::divmod(x, y);
        },
        [](auto... args) { arithmetic::divmod_into(args...); });
    RADIX_BIND_KERNEL(unary, arithmetic, abs, true);
    RADIX_BIND_KERNEL(unary, arithmetic, trunc, true);
    RADIX_BIND_KERNEL(unary, arithmetic, floor, true);
    RADIX_BIND_KERNEL(unary, arithmetic, ceil, true);
    RADIX_BIND_KERNEL(unary, arithmetic, round, true);
    RADIX_BIND_KERNEL(binary, arithmetic, add, true);
    RADIX_BIND_KERNEL(binary, arithmetic, subtract, true);
    RADIX_BIND_KERNEL(binary, arithmetic, multiply, true);
    RADIX_BIND_KERNEL(binary, arithmetic, divide, true);
    RADIX_BIND_KERNEL(binary, arithmetic, fmod, false);
    RADIX_BIND_KERNEL(unary, arithmetic, negate, true);
    RADIX_BIND_KERNEL(unary, arithmetic, rint, true);
    RADIX_BIND_KERNEL(binary, arithmetic, copysign, true);
    RADIX_BIND_KERNEL(binary, arithmetic, minimum, true);
    RADIX_BIND_KERNEL(binary, arithmetic, maximum, true);
    RADIX_BIND_KERNEL(binary, arithmetic, fmin, true);
    RADIX_BIND_KERNEL(binary, arithmetic, fmax, true);
    RADIX_BIND_KERNEL(binary, arithmetic, nextafter, true);
    RADIX_BIND_KERNEL(binary, arithmetic, ieee_remainder, false);
    RADIX_BIND_KERNEL(binary, arithmetic, floor_divide, false);
    RADIX_BIND_KERNEL(binary, arithmetic, remainder, false);
    RADIX_BIND_KERNEL(ternary, arithmetic, multiply_add, true);
    RADIX_BIND_KERNEL(ternary, arithmetic, fma, true);
    RADIX_BIND_KERNEL(ternary, arithmetic, clip, true);
}
