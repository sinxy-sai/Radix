#pragma once

#include "compensated.hpp"
#include "inverse_coefficients.hpp"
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
template<class Ops, class V>
RADIX_KERNEL_INLINE Split<V> odd_series(const Split<V>& x, const Split<V>& z, double c,
                                        double c_low, const V& p) noexcept {
    const auto cube = multiply<Ops>(x, z);
    const auto first = multiply<Ops>(cube, Split<V>{c, c_low});
    const auto a = fast_sum(x.hi, first.hi);
    return fast_sum(a.hi, (a.lo + x.lo) + (first.lo + cube.hi * (z.hi * p)));
}

template<class Ops, class V>
RADIX_KERNEL_INLINE Split<V> sine(const Split<V>& x, const Split<V>& z) noexcept {
    static constexpr auto c = trig_coefficients<1>();
    V p = c.back();
    for (int i = 9; i >= 2; --i) p = c[i] + z.hi * p;
    return odd_series<Ops>(x, z, -1. / 6, -0x1.5555555555555p-57, p);
}

template<class Ops, class V>
RADIX_KERNEL_INLINE Split<V> cosine(const Split<V>& z) noexcept {
    static constexpr auto c = trig_coefficients<0>();
    V p = c.back();
    for (int i = 9; i >= 3; --i) p = c[i] + z.hi * p;
    const auto a = fast_sum(V{1.0}, z.hi * -0.5);
    const auto fourth = multiply<Ops>(z, z);
    const auto b = multiply<Ops>(fourth, Split<V>{1. / 24, 0x1.5555555555555p-59});
    const auto c4 = fast_sum(a.hi, b.hi);
    return fast_sum(c4.hi, (c4.lo + (a.lo - z.lo * 0.5)) + (b.lo + fourth.hi * (z.hi * p)));
}

// For tangent the two rounded series alone can introduce several ULPs,
// particularly near a pole. Apply one correction using both low parts.
template<class Ops, class V>
RADIX_KERNEL_INLINE Split<V> quotient(const Split<V>& a, const Split<V>& b) noexcept {
    const V q = a.hi / b.hi;
    const V error = Ops::difference(a.hi, q, b.hi) + (a.lo - q * b.lo);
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
RADIX_KERNEL_INLINE V inverse_tail(const double (&c)[N], const V& z) noexcept {
    static_assert(N % 2 == 0);
    const V w = z * z;
    V even = c[N - 2], odd = c[N - 1];
    for (int i = N - 4; i >= 0; i -= 2) {
        even = c[i] + w * even;
        odd = c[i + 1] + w * odd;
    }
    return even + z * odd;
}

// The inverse kernels have larger fifth-order terms than sine. Retain
// their low parts and interpolate only the remainder starting at x^7.
template<class Ops, class V>
RADIX_KERNEL_INLINE Split<V> inverse_series(const Split<V>& x, const Split<V>& z,
                                            double c3, double c3lo, double c5, double c5lo,
                                            const V& tail) noexcept {
    const V t = z.hi * c5;
    const auto lead = fast_sum(V{c3}, t);
    const V low = (lead.lo + c3lo) + (Ops::residual(z.hi, V{c5}, t) + (z.hi * c5lo + z.lo * c5));
    const auto cube = multiply<Ops>(x, z);
    const auto delta = multiply<Ops>(cube, {lead.hi, low + (z.hi * z.hi) * tail});
    const auto a = fast_sum(x.hi, delta.hi);
    return fast_sum(a.hi, (a.lo + x.lo) + delta.lo);
}

// |x| <= tan(pi/8).
template<class Ops, class V>
RADIX_KERNEL_INLINE Split<V> atan_small(const Split<V>& x) noexcept {
    const auto z = multiply<Ops>(x, x);
    return inverse_series<Ops>(x, z, -1. / 3, -0x1.5555555555555p-56,
                               1. / 5, -0x1.999999999999ap-57, inverse_tail(tables::atan_tail, z.hi));
}

// asin(x) for 0 <= x <= 1/2.
template<class Ops, class V>
RADIX_KERNEL_INLINE Split<V> asin_small(const Split<V>& x) noexcept {
    const auto z = multiply<Ops>(x, x);
    return inverse_series<Ops>(x, z, 1. / 6, 0x1.5555555555555p-57,
                               3. / 40, 0x1.999999999999ap-59, inverse_tail(tables::asin_tail, z.hi));
}

template<class Ops, class V>
inline Split<V> corrected_root(const V& t, const V& s) noexcept {
    return {s, Ops::difference(t, s, s) / (2. * s)};
}

}  // namespace radix::backend::math
