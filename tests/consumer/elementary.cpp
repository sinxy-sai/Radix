#include <radix/elementary.hpp>

template <radix::Real T> bool complex_hyperbolic() {
    using C = radix::Complex<T>;
    namespace el = radix::elementary;
    const C x{T{0.25}, T{-0.5}};
    return el::sinh<C>(x) == el::sinh(x) && el::cosh<C>(x) == el::cosh(x) && el::tanh<C>(x) == el::tanh(x) &&
           el::asinh<C>(x) == el::asinh(x) && el::acosh<C>(x) == el::acosh(x) &&
           el::atanh<C>(x) == el::atanh(x);
}

int main() {
    if (!complex_hyperbolic<float>() || !complex_hyperbolic<double>()) return 5;
    const float x[]{1, 2};
    const auto y = radix::elementary::log<float>(x);
    const auto [s, c] = radix::elementary::sincos<float>(x);
    if (s[0] != radix::elementary::sin(1.f) || c[1] != radix::elementary::cos(2.f)) return 2;
    if (radix::elementary::hypot(3.f, 4.f) != 5 || radix::elementary::cbrt(-8.) != -2) return 3;
    if (radix::elementary::sinh(0.) != 0 || radix::elementary::sinpi(.5) != 1) return 4;
    return y[0] == 0 && y[1] > 0 && radix::elementary::pow(2., 3.) == 8 ? 0 : 1;
}
