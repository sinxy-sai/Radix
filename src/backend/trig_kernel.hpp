#pragma once

#include "compensated.hpp"
#include <radix/core/constants.hpp>
#include <array>

namespace radix::backend::math {

inline constexpr double half_pi = constants::pi<double> / 2;
inline constexpr double half_pi_low = 0x1.1a62633145c07p-54;
inline constexpr double two_over_pi = 0x1.45f306dc9c883p-1;

// For |x| < 2^20 the first two products are exact. Keep the error from
// subtracting the middle part even when the remainder is not tiny.
template<class V>
inline Split<V> subtract_quadrants(const V& x, const V& n) noexcept {
    const V first = x - n * 0x1.921fb54p+0;
    const auto r = sum(first, n * -0x1.10b4611p-30);
    return fast_sum(r.hi, r.lo - n * 0x1.4c4c6628b80dcp-59);
}

template<int Offset>
constexpr auto trig_coefficients() {
    std::array<double, 11> c{};
    c[0] = 1;
    for (int i = 1; i <= 10; ++i) {
        const int n = 2 * i + Offset;
        c[i] = -c[i - 1] / (n * (n - 1));
    }
    return c;
}

// Evaluate x + x^3 * (c + x^2 * p). Keep the residuals of the cubic
// term and of the last addition for subsequent ratios and angle offsets.
template<class V>
RADIX_KERNEL_INLINE Split<V> odd_series(const Split<V>& x, const Split<V>& z, double c,
                                        double c_low, const V& p) noexcept {
    const auto cube = multiply(x, z);
    const auto first = multiply(cube, Split<V>{c, c_low});
    const auto a = fast_sum(x.hi, first.hi);
    return fast_sum(a.hi, (a.lo + x.lo) + (first.lo + cube.hi * (z.hi * p)));
}

template<class V>
RADIX_KERNEL_INLINE Split<V> sine(const Split<V>& x, const Split<V>& z) noexcept {
    static constexpr auto c = trig_coefficients<1>();
    V p = c.back();
    for (int i = 9; i >= 2; --i) p = c[i] + z.hi * p;
    return odd_series(x, z, -1. / 6, -0x1.5555555555555p-57, p);
}

template<class V>
RADIX_KERNEL_INLINE Split<V> cosine(const Split<V>& z) noexcept {
    static constexpr auto c = trig_coefficients<0>();
    V p = c.back();
    for (int i = 9; i >= 3; --i) p = c[i] + z.hi * p;
    const auto a = fast_sum(V{1.0}, z.hi * -0.5);
    const auto fourth = multiply(z, z);
    const auto b = multiply(fourth, Split<V>{1. / 24, 0x1.5555555555555p-59});
    return fast_sum(a.hi, (a.lo - z.lo * 0.5) + (b.hi + (b.lo + fourth.hi * (z.hi * p))));
}

// For tangent the two rounded series alone can introduce several ULPs,
// particularly near a pole. Apply one correction using both low parts.
template<class V>
RADIX_KERNEL_INLINE Split<V> quotient(const Split<V>& a, const Split<V>& b) noexcept {
    const V q = a.hi / b.hi;
    const V p = q * b.hi;
    const V error = (a.hi - p) - product_error(q, b.hi, p) + (a.lo - q * b.lo);
    return fast_sum(q, error / b.hi);
}

// Add a multiple of pi/2 before rounding to one double.
template<class V>
inline Split<V> offset(double units, const Split<V>& x) noexcept {
    const auto a = sum(V{units * half_pi}, x.hi);
    return fast_sum(a.hi, a.lo + (units * half_pi_low + x.lo));
}

// The longer inverse series are split into two independent Horner chains.
template<std::size_t N, class V>
RADIX_KERNEL_INLINE V inverse_tail(const std::array<double, N>& c, const V& z) noexcept {
    static_assert(N % 2 == 0);
    const V w = z * z;
    V even = c[N - 2], odd = c[N - 1];
    for (int i = N - 4; i >= 2; i -= 2) {
        even = c[i] + w * even;
        odd = c[i + 1] + w * odd;
    }
    return even + z * odd;
}

// |x| <= tan(pi/8).
template<class V>
inline Split<V> atan_small(const Split<V>& x) noexcept {
    static constexpr auto c = [] {
        std::array<double, 26> a{};
        for (int i = 2; i <= 25; ++i) a[i] = (i % 2 ? -1. : 1.) / (2 * i + 1);
        return a;
    }();
    const auto z = multiply(x, x);
    return odd_series(x, z, -1. / 3, -0x1.5555555555555p-56, inverse_tail(c, z.hi));
}

// asin(x) for 0 <= x <= 1/2. Coefficients follow from integrating
// (1-x^2)^(-1/2). The omitted terms start at degree 65.
template<class V>
inline Split<V> asin_small(const Split<V>& x) noexcept {
    static constexpr auto c = [] {
        std::array<double, 32> a{};
        a[0] = 1;
        for (int i = 1; i < 32; ++i) {
            const int n = 2 * i;
            a[i] = a[i - 1] * ((n - 1) * (n - 1)) / (n * (n + 1));
        }
        return a;
    }();
    const auto z = multiply(x, x);
    return odd_series(x, z, 1. / 6, 0x1.5555555555555p-57, inverse_tail(c, z.hi));
}

template<class V>
inline Split<V> corrected_root(const V& t, const V& s) noexcept {
    const V sq = s * s;
    return {s, ((t - sq) - product_error(s, s, sq)) / (2. * s)};
}

}  // namespace radix::backend::math
