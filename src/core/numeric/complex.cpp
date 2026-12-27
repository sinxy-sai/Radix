#include <radix/core/traits.hpp>
#include "complex_division.hpp"
#include "exact.hpp"

namespace radix::detail {
namespace {

struct ScalarOps {
    static double fma(double a, double b, double c) noexcept { return std::fma(a, b, c); }
    static double abs(double a) noexcept { return std::abs(a); }
};

template <Real T> RADIX_COLD Complex<T> exact_division(Complex<T> x, Complex<T> y) noexcept {
    const auto a = x.real(), b = x.imag(), c = y.real(), d = y.imag();
    numeric::ExactSum<T> den, re, im;
    den.product(c, c);
    den.product(d, d);
    re.product(a, c);
    re.product(b, d);
    im.product(b, c);
    im.product(-a, d);
    // A negative divisor can determine the sign of an exactly zero
    // component. Use the platform convention only at an exact zero.
    auto r = re.divided_by(den), i = im.divided_by(den);
    if (!r || !i) {
        const auto z = x / y;
        if (!r && !re.finite_sign() && z.real() == 0) r = z.real();
        if (!i && !im.finite_sign() && z.imag() == 0) i = z.imag();
    }
    return {r, i};
}

} // namespace

template <Real T> Complex<T> complex_divide(Complex<T> x, Complex<T> y) noexcept {
    const double a = x.real(), b = x.imag(), c = y.real(), d = y.imag();
    if (!is_finite(a) || !is_finite(b) || !is_finite(c) || !is_finite(d) || (!c && !d)) return x / y;
    if (!d && a && b) return {x.real() / y.real(), x.imag() / y.real()};
    if (!c && a && b) return {x.imag() / y.imag(), -x.real() / y.imag()};
    if constexpr (std::same_as<T, float>) {
        // Binary32 products are exact in binary64. Only the two sums
        // and the division contribute to relative roundoff.
        const auto den = c * c + d * d;
        const auto r = (a * c + b * d) / den, i = (b * c - a * d) / den;
        const auto sure = [](double v) {
            return v != 0 && float(v * (1. - 0x1p-49)) == float(v * (1. + 0x1p-49));
        };
        if (sure(r) && sure(i)) return {float(r), float(i)};
    } else {
        const auto ordinary = [](double t) {
            return !t || (std::abs(t) >= 0x1p-200 && std::abs(t) <= 0x1p200);
        };
        if (ordinary(a) && ordinary(b) && ordinary(c) && ordinary(d)) {
            const auto den = numeric::two_products<ScalarOps>(c, c, d, d);
            const auto inv = 1. / den.hi;
            const auto r =
                numeric::quotient_bounds<ScalarOps>(numeric::two_products<ScalarOps>(a, c, b, d), den, inv);
            const auto i =
                numeric::quotient_bounds<ScalarOps>(numeric::two_products<ScalarOps>(b, c, -a, d), den, inv);
            if (r.hi && i.hi && r.hi == r.lo && i.hi == i.lo) return {r.hi, i.hi};
        }
    }
    return exact_division(x, y);
}

template Complex<float> complex_divide(Complex<float>, Complex<float>) noexcept;
template Complex<double> complex_divide(Complex<double>, Complex<double>) noexcept;

} // namespace radix::detail
