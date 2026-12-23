#include <radix/elementary.hpp>
#include <radix/core/constants.hpp>
#include "backend/scalar/elementwise.hpp"
#include "reduction.hpp"

#include <array>
#include <cmath>

namespace radix::elementary {
namespace {

constexpr double pi = constants::pi<double>;
constexpr double half_pi = pi / 2;

template<int Offset>
constexpr auto coefficients() {
    std::array<double, 10> c{};
    c[0] = 1;
    for (int i = 1; i < 10; ++i) {
        const int n = 2 * i + Offset;
        c[i] = -c[i - 1] / (n * (n - 1));
    }
    return c;
}

// On [-pi/4, pi/4] use even polynomials in x with a leading factor x for sine.
template<bool Sine>
double series(double x) noexcept {
    constexpr auto c = coefficients<Sine ? 1 : 0>();
    const double z = x * x;
    double p = c.back();
    for (int i = 8; i >= 1; --i) p = c[i] + z * p;
    if constexpr (Sine) {
        return x + (x * z) * p;
    } else {
        return 1 + z * p;
    }
}

template<bool Cosine>
double circular(double x) noexcept {
    if (!std::isfinite(x)) return constants::quiet_nan<double>;
    if (x == 0) return Cosine ? 1.0 : x;
    const auto [q, r] = detail::reduce_angle(std::abs(x));
    const unsigned phase = (q + static_cast<unsigned>(Cosine)) & 3u;
    const double v = (phase & 1u) ? series<false>(r) : series<true>(r);
    const bool negative = (phase >= 2) != (!Cosine && x < 0);
    return negative ? -v : v;
}

// atan(t) on [0,1]. The addition formula around pi/4 reduces the
// series argument to |z| <= sqrt(2)-1.
double atan_unit(double t) noexcept {
    constexpr auto reciprocals = [] {
        std::array<double, 22> a{};
        for (int i = 0; i < 22; ++i) a[i] = 1.0 / (2 * i + 1);
        return a;
    }();
    const bool shift = t > constants::sqrt2<double> - 1;
    const double z = shift ? (t - 1) / (t + 1) : t;
    const double u = z * z;
    double p = reciprocals.back();
    for (int i = 20; i >= 1; --i) p = reciprocals[i] - u * p;
    const double a = z - (z * u) * p;
    return shift ? pi / 4 + a : a;
}

double angle(double y, double x) noexcept {
    if (std::isnan(x) || std::isnan(y)) return constants::quiet_nan<double>;
    if (y == 0) return std::copysign(std::signbit(x) ? pi : 0.0, y);
    if (x == 0) return std::copysign(half_pi, y);
    const double ax = std::abs(x), ay = std::abs(y);
    double a;
    if (ax == ay) a = pi / 4;  // Includes pairs of infinities.
    else if (ay < ax) a = atan_unit(ay / ax);
    else a = half_pi - atan_unit(ax / ay);
    if (x < 0) a = pi - a;
    return std::copysign(a, y);
}

double complementary_side(double x) noexcept {
    // Factoring keeps precision close to |x| = 1.
    return elementary::sqrt((1.0 - x) * (1.0 + x));
}

}  // namespace

template<Real T> T sin(T x) noexcept { return static_cast<T>(circular<false>(x)); }
template<Real T> T cos(T x) noexcept { return static_cast<T>(circular<true>(x)); }

template<Real T>
T tan(T x) noexcept {
    if (!std::isfinite(x)) return constants::quiet_nan<T>;
    if (x == 0) return x;
    const auto [q, r] = detail::reduce_angle(std::abs(static_cast<double>(x)));
    const double s = series<true>(r), c = series<false>(r);
    const double t = (q & 1u) ? -c / s : s / c;
    return static_cast<T>(x < 0 ? -t : t);
}

template<Real T> T atan2(T y, T x) noexcept { return static_cast<T>(angle(y, x)); }
template<Real T> T atan(T x) noexcept { return static_cast<T>(angle(x, 1)); }

template<Real T>
T asin(T x) noexcept {
    if (std::abs(x) > 1) return constants::quiet_nan<T>;
    return static_cast<T>(angle(x, complementary_side(x)));
}

template<Real T>
T acos(T x) noexcept {
    if (std::abs(x) > 1) return constants::quiet_nan<T>;
    return static_cast<T>(angle(complementary_side(x), x));
}

RADIX_UNARY(sin);
RADIX_UNARY(cos);
RADIX_UNARY(tan);
RADIX_UNARY(asin);
RADIX_UNARY(acos);
RADIX_UNARY(atan);
RADIX_BINARY(atan2);

}  // namespace radix::elementary
