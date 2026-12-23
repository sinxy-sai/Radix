#include <radix/elementary.hpp>
#include "backend/scalar/elementwise.hpp"
#include "backend/trig_kernel.hpp"
#include "reduction.hpp"

#include <cmath>

namespace radix::elementary {
namespace {

namespace math = backend::math;
using Pair = math::Split<double>;
constexpr double pi = constants::pi<double>;
constexpr double half_pi = math::half_pi;
constexpr double nan_value = constants::quiet_nan<double>;
constexpr double inf = constants::infinity<double>;

template<bool Cosine>
double circular(double x) noexcept {
    if (!(std::abs(x) < inf)) return nan_value;
    if (std::abs(x) < 0x1p-27) return Cosine ? 1.0 : x;
    const auto [q, r] = detail::reduce_angle(std::abs(x));
    const unsigned phase = (q + static_cast<unsigned>(Cosine)) & 3u;
    const auto z = math::multiply(r, r);
    const double v = (phase & 1u) ? math::cosine(z).hi : math::sine(r, z).hi;
    const bool negative = (phase >= 2) != (!Cosine && x < 0);
    return negative ? -v : v;
}

using math::offset;

// atan(n/d) for 0 <= n < d. Above tan(pi/8), reduce around pi/4
// directly from n and d so the leading quotient is never rounded twice.
Pair atan_unit(double n, double d) noexcept {
    if (d == inf || n < 0x1p-30 * d) return {n / d, 0};
    if (d > 0x1p970) { n *= 0x1p-600; d *= 0x1p-600; }
    if (d < 0x1p-900) { n *= 0x1p600; d *= 0x1p600; }
    const bool shift = n > (constants::sqrt2<double> - 1) * d;
    const Pair x = shift ? math::quotient(math::sum(n, -d), math::sum(n, d))
                         : (d == 1 ? Pair{n, 0} : math::quotient(Pair{n, 0}, Pair{d, 0}));
    const auto a = math::atan_small(x);
    return shift ? offset(0.5, a) : a;
}

double angle(double y, double x) noexcept {
    if (std::isnan(x) || std::isnan(y)) return nan_value;
    if (y == 0) return std::copysign(std::signbit(x) ? pi : 0.0, y);
    if (x == 0) return std::copysign(half_pi, y);
    const double ax = std::abs(x), ay = std::abs(y);
    Pair a;
    if (ax == ay) a = {pi / 4, math::half_pi_low / 2};  // Includes infinities.
    else if (ay < ax) a = atan_unit(ay, ax);
    else {
        const auto t = atan_unit(ax, ay);
        a = offset(1, Pair{-t.hi, -t.lo});
    }
    if (x < 0) a = offset(2, Pair{-a.hi, -a.lo});
    return std::copysign(a.hi, y);
}

template<bool Acos>
double inverse(double x) noexcept {
    const double ax = std::abs(x);
    if (!(ax <= 1)) return nan_value;
    if (ax == 1) return Acos ? (x < 0 ? pi : 0) : std::copysign(half_pi, x);
    if (ax <= 0.5) {
        const auto a = math::asin_small(Pair{ax, 0});
        if constexpr (!Acos) return std::copysign(a.hi, x);
        return offset(1, x < 0 ? a : Pair{-a.hi, -a.lo}).hi;
    }
    // 1-|x| is exact here. Carry the square root residual into the
    // half-angle series, especially for acos near its zero at +1.
    const double t = (1 - ax) * 0.5;
    const double s = elementary::sqrt(t);
    const auto a = math::asin_small(math::corrected_root(t, s));
    const Pair minus_twice{-2 * a.hi, -2 * a.lo};
    if constexpr (Acos) return x < 0 ? offset(2, minus_twice).hi : 2 * a.hi;
    return std::copysign(offset(1, minus_twice).hi, x);
}

}  // namespace

template<Real T> T sin(T x) noexcept { return static_cast<T>(circular<false>(x)); }
template<Real T> T cos(T x) noexcept { return static_cast<T>(circular<true>(x)); }

template<Real T>
T tan(T x) noexcept {
    if (!(std::abs(x) < inf)) return constants::quiet_nan<T>;
    if (std::abs(x) < 0x1p-27) return x;
    const auto [q, r] = detail::reduce_angle(std::abs(static_cast<double>(x)));
    const auto z = math::multiply(r, r);
    const auto s = math::sine(r, z), c = math::cosine(z);
    const double t = (q & 1u) ? -math::quotient(c, s).hi : math::quotient(s, c).hi;
    return static_cast<T>(x < 0 ? -t : t);
}

template<Real T> T atan2(T y, T x) noexcept { return static_cast<T>(angle(y, x)); }
template<Real T>
T atan(T x) noexcept {
    const double a = std::abs(static_cast<double>(x));
    if (!(a >= 0x1p-27)) return x;  // Includes NaN and signed zero.
    if (a <= 1) return static_cast<T>(std::copysign(atan_unit(a, 1).hi, x));
    const auto t = atan_unit(1, a);
    return static_cast<T>(std::copysign(offset(1, Pair{-t.hi, -t.lo}).hi, x));
}
template<Real T> T asin(T x) noexcept { return static_cast<T>(inverse<false>(x)); }
template<Real T> T acos(T x) noexcept { return static_cast<T>(inverse<true>(x)); }

RADIX_SIMD_UNARY(sin);
RADIX_SIMD_UNARY(cos);
RADIX_SIMD_UNARY(tan);
RADIX_SIMD_UNARY(asin);
RADIX_SIMD_UNARY(acos);
RADIX_SIMD_UNARY(atan);
RADIX_SIMD_BINARY(atan2);

}  // namespace radix::elementary
