#include <radix/elementary.hpp>
#include <radix/core/constants.hpp>
#include "backend/scalar/elementwise.hpp"

#include <array>
#include <cmath>
#include <cstdint>

namespace radix::elementary {
namespace {

constexpr double inf = constants::infinity<double>;
constexpr double nan_value = constants::quiet_nan<double>;
constexpr double ln2 = constants::ln2<double>;
constexpr double inv_ln2 = 0x1.71547652b82fep+0;

constexpr auto reciprocal_factorials() {
    std::array<double, 17> c{};
    c[0] = 1;
    for (int i = 1; i <= 16; ++i) c[i] = c[i - 1] / i;
    return c;
}

// exp(r) - 1 on [-ln(2)/2, ln(2)/2]. Keep the linear term for tiny r.
double exp_tail(double r) noexcept {
    constexpr auto c = reciprocal_factorials();
    double p = c.back();
    for (int i = 15; i >= 2; --i) p = c[i] + r * p;
    return r + r * r * p;
}

int nearest(double x) noexcept {
    // Only called after the exponent bounds have been checked.
    return static_cast<int>(x + std::copysign(0.5, x));
}

double exponential(double x, double low, bool minus_one) noexcept {
    if (std::isnan(x) || x == 0) return minus_one ? x : 1.0 + x;
    if (x > 710) return inf;
    if (x < -746) return minus_one ? -1 : 0;
    const int k = nearest(x * inv_ln2);
    // Split ln(2) so the product with the first term is exact.
    const double r = (x - k * 0x1.62e42fep-1) + (low - k * 0x1.f473de6af278fp-30);
    const double tail = exp_tail(r);
    if (minus_one) {
        if (k == 0) return tail;
        if (k == 1) return 1 + 2 * tail;
        if (k == -1) return 0.5 * (tail - 1);
    }
    return std::ldexp(1 + tail, k) - static_cast<double>(minus_one);
}

// Keep low parts for pow. Rounding log(x) before multiplying by y can lose
// many ulps of the answer, especially for x close to one and large |y|.
struct Split {
    double hi, lo;
};

Split sum(double a, double b) noexcept {
    const double s = a + b;
    const double v = s - a;
    return {s, (a - (s - v)) + (b - v)};
}

Split plus(Split a, Split b) noexcept {
    const auto s = sum(a.hi, b.hi);
    return sum(s.hi, s.lo + (a.lo + b.lo));
}

Split times(Split a, Split b) noexcept {
    const double p = a.hi * b.hi;
    return sum(p, std::fma(a.hi, b.hi, -p) + (a.hi * b.lo + a.lo * b.hi));
}

Split reciprocal(double n) noexcept {
    const double hi = 1 / n;
    return {hi, std::fma(-hi, n, 1.0) / n};
}

// x > 0 and finite. Reduce to m in [sqrt(1/2), sqrt(2)] and expand
// log(m) = 2t(1 + t^2/3 + t^4/5 + ...), t = (m-1)/(m+1).
Split log_positive(double x) noexcept {
    int k;
    double m = std::frexp(x, &k);
    if (m < constants::sqrt2<double> / 2) {
        m *= 2;
        --k;
    }
    const Split exponent = times({static_cast<double>(k), 0}, {ln2, 0x1.abc9e3b39803fp-56});
    if (m == 1) return exponent;
    const auto d = sum(m, 1);
    const double t = (m - 1) / d.hi;
    const Split ratio{t, (std::fma(-t, d.hi, m - 1) - t * d.lo) / d.hi};
    const auto z = times(ratio, ratio);
    // z < 0.03. The tail is multiplied by z^4, so only the leading
    // coefficients need the extra precision of a split value.
    double tail = 1.0 / 25;
    for (int n = 23; n >= 9; n -= 2) tail = 1.0 / n + z.hi * tail;
    Split p{tail, 0};
    for (int n = 7; n >= 3; n -= 2) p = plus(reciprocal(n), times(z, p));
    p = plus({1, 0}, times(z, p));
    return plus(exponent, times({2 * ratio.hi, 2 * ratio.lo}, p));
}

double logarithm(double x, Split scale) noexcept {
    if (x == 0) return -inf;
    if (x < 0) return nan_value;
    if (!std::isfinite(x)) return x;
    const auto l = log_positive(x);
    return scale.hi == 1 ? l.hi : times(l, scale).hi;
}

double power(double x, double y) noexcept {
    if (y == 0 || x == 1) return 1;
    if (std::isnan(x) || std::isnan(y)) return nan_value;
    const double ax = std::abs(x), ay = std::abs(y);
    if (std::isinf(y)) {
        if (ax == 1) return 1;
        return (ax > 1) == (y > 0) ? inf : 0;
    }
    // All representable binary64 integers at and above 2^53 are even.
    bool odd = false;
    if (std::signbit(x) && ay < 0x1p53) {
        const auto n = static_cast<std::uint64_t>(ay);
        const bool integer = static_cast<double>(n) == ay;
        if (!integer && ax != 0 && ax != inf) return nan_value;
        odd = integer && (n & 1u);
    }
    if (ax == 0 || ax == inf) {
        const double v = (ax == inf) == (y > 0) ? inf : 0;
        return odd ? -v : v;
    }
    if (y == 1) return x;
    if (y == -1) return 1 / x;
    if (y == 2) return x * x;
    if (y == 0.5) return elementary::sqrt(x);
    const auto l = log_positive(ax);
    const double high = l.hi * y;
    const double low = std::abs(high) < 747 ? std::fma(l.hi, y, -high) + l.lo * y : 0;
    const double v = exponential(high, low, false);
    return odd ? -v : v;
}

}  // namespace

template<Real T> T exp(T x) noexcept { return static_cast<T>(exponential(x, 0, false)); }
template<Real T> T expm1(T x) noexcept { return static_cast<T>(exponential(x, 0, true)); }

template<Real T>
T exp2(T x) noexcept {
    if (std::isnan(x)) return x;
    if (x >= 1024) return constants::infinity<T>;
    if (x <= -1075) return T{0};
    const int k = nearest(x);
    const double r = (static_cast<double>(x) - k) * ln2;
    return static_cast<T>(std::ldexp(1 + exp_tail(r), k));
}

template<Real T> T log(T x) noexcept { return static_cast<T>(logarithm(x, {1, 0})); }

template<Real T>
T log1p(T x) noexcept {
    if (x == -1) return -constants::infinity<T>;
    if (x < -1) return constants::quiet_nan<T>;
    if (!std::isfinite(x) || x == 0) return x;
    const auto u = sum(1, x);
    const auto l = log_positive(u.hi);
    return static_cast<T>(l.hi + (l.lo + u.lo / u.hi));
}

template<Real T>
T log2(T x) noexcept {
    return static_cast<T>(logarithm(x, {inv_ln2, 0x1.777d0ffda0d24p-56}));
}

template<Real T>
T log10(T x) noexcept {
    return static_cast<T>(logarithm(x, {0x1.bcb7b1526e50ep-2, 0x1.95355baaafad3p-57}));
}

template<Real T> T pow(T x, T y) noexcept { return static_cast<T>(power(x, y)); }

RADIX_UNARY(exp);
RADIX_UNARY(expm1);
RADIX_UNARY(exp2);
RADIX_UNARY(log);
RADIX_UNARY(log1p);
RADIX_UNARY(log2);
RADIX_UNARY(log10);
RADIX_BINARY(pow);

}  // namespace radix::elementary
