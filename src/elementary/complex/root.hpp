#pragma once

#include "elementary/kernels/complex_root.hpp"
#include "elementary/kernels/rounding.hpp"
#include <radix/elementary.hpp>
#include <cmath>

namespace radix::elementary::detail::complex_root {

template <class Ops> struct Scalar : Ops {
    static double root(double x) noexcept { return std::sqrt(x); }
};

template <Real R> RADIX_COLD R correct(double x, double y, R estimate, bool large) noexcept;
RADIX_COLD std::pair<double, double> scaled(double x, double y) noexcept;

template <Real R, class Ops>
inline R rounded(numeric::Split<double> p, double x, double y, bool large) noexcept {
    const auto [lo, hi] = endpoints<R, Ops>(p);
    if (R(lo) == R(hi)) return R(lo);
    return correct(x, y, R(lo), large);
}

template <class Ops, ComplexScalar T> T scalar(T z) noexcept {
    using R = typename T::value_type;
    const auto x = z.real(), y = z.imag();
    const double a = std::abs(x), b = std::abs(y);
    R t, u;
    if (a <= 0x1p480 && b >= 0x1p-480 && b <= 0x1p480) {
        const auto r = parts<R, Scalar<Ops>>(a, b, b);
        t = rounded<R, Ops>(r.large, a, b, true);
        u = rounded<R, Ops>(r.small, a, b, false);
    } else if (y == 0 && !std::isnan(x)) {
        const R root = elementary::sqrt(std::abs(x));
        return x < 0 ? T{R{}, std::copysign(root, y)} : T{root, y};
    } else if constexpr (std::same_as<R, float>) {
        return T(std::sqrt(Complex<double>(z)));
    } else {
        if (!std::isfinite(a) || !std::isfinite(b)) return std::sqrt(z);
        const auto result = scaled(a, b);
        t = result.first;
        u = result.second;
    }
    return x < 0 ? T{u, std::copysign(t, y)} : T{t, std::copysign(u, y)};
}

} // namespace radix::elementary::detail::complex_root
