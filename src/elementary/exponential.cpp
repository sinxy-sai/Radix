#include <radix/elementary.hpp>
#include <radix/core/constants.hpp>
#include "backend/scalar/elementwise.hpp"
#include "backend/exp_coefficients.hpp"
#include "backend/log_kernel.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>

namespace radix::elementary {
namespace {

constexpr double inf = constants::infinity<double>;
constexpr double nan_value = constants::quiet_nan<double>;
constexpr double ln2 = constants::ln2<double>;
using backend::exp_constants::inv_ln2;

// exp(r) - 1 on [-ln(2)/2, ln(2)/2]. Keep the linear term for tiny r.
double exp_tail(double r) noexcept {
    constexpr auto& c = backend::exp_constants::reciprocal_factorials;
    double p = c.back();
    for (int i = 15; i >= 2; --i) p = c[i] + r * p;
    return r + r * r * p;
}

int nearest(double x) noexcept {
    // Only called after the exponent bounds have been checked.
    return static_cast<int>(x + std::copysign(0.5, x));
}

double restore_scale(double m, int k) noexcept {
    if (k < -1022 || k > 1023) return std::ldexp(m, k);
    return m * std::bit_cast<double>(static_cast<std::uint64_t>(k + 1023) << 52);
}

double exponential(double x, bool minus_one) noexcept {
    if (std::isnan(x) || x == 0) return minus_one ? x : 1.0 + x;
    if (x > 710) return inf;
    if (x < -746) return minus_one ? -1 : 0;
    const int k = nearest(x * inv_ln2);
    // Split ln(2) so the product with the first term is exact.
    const double r = (x - k * backend::exp_constants::ln2_head)
                   - k * backend::exp_constants::ln2_tail;
    const double tail = exp_tail(r);
    if (minus_one) {
        if (k == 0) return tail;
        if (k == 1) return 1 + 2 * tail;
        if (k == -1) return 0.5 * (tail - 1);
    }
    return restore_scale(1 + tail, k) - static_cast<double>(minus_one);
}

using backend::math::Split;
using backend::math::multiply;
using backend::math::sum;
namespace tables = backend::tables;

// Positive finite x. Only subnormals need an extra normalization step.
RADIX_KERNEL_INLINE Split<double> log_positive(double x) noexcept {
    int correction = 0;
    if (x < 0x1p-1022) {
        x *= 0x1p54;
        correction = -54;
    }
    const auto bits = std::bit_cast<std::uint64_t>(x);
    const int k = static_cast<int>(bits >> 52) - 1023 + correction;
    const auto fraction = bits & 0xfffffffffffffULL;
    const double m = std::bit_cast<double>(fraction | 0x3ff0000000000000ULL);
    const unsigned i = static_cast<unsigned>((fraction + (1ULL << 45)) >> 46);
    return backend::math::log_kernel(static_cast<double>(k), m, 1.0 + i * 0x1p-6,
                                     tables::inverse[i], tables::log_hi[i], tables::log_lo[i]);
}

double logarithm(double x, Split<double> scale) noexcept {
    if (!(x > 0 && x < inf)) {
        if (x == 0) return -inf;
        return x < 0 ? nan_value : x;
    }
    const auto l = log_positive(x);
    return scale.hi == 1 ? l.hi : multiply(l, scale).hi;
}

// A rounded significand of 1 at exponent -1075 is exactly halfway
// between zero and denorm_min. Decide before the second rounding.
bool above_half_min(double base, double y, Split<double> p) noexcept {
    int exponent;
    if (std::frexp(base, &exponent) == 0.5) {
        // The exact power-of-two tie rounds to even (zero).
        const auto z = multiply(Split<double>{static_cast<double>(exponent - 1), 0}, {y, 0});
        return (z.hi + 1075) + z.lo > 0;
    }
    const auto boundary = multiply(Split<double>{-1075, 0}, {ln2, 0x1.abc9e3b39803fp-56});
    return (p.hi - boundary.hi) + (p.lo - boundary.lo) > 0;
}

double power(double x, double y) noexcept {
    if (y == 0 || x == 1) return 1;
    const double ax = std::abs(x), ay = std::abs(y);
    bool odd = false;
    if (!(x > 0 && x < inf && ay < inf)) {
        if (std::isnan(x) || std::isnan(y)) return nan_value;
        if (ay == inf) {
            if (ax == 1) return 1;
            return (ax > 1) == (y > 0) ? inf : 0;
        }
        // All representable binary64 integers at and above 2^53 are even.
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
        if (ax == 1) return odd ? -1 : 1;
    }
    if (y == 1) return x;
    if (y == -1) return 1 / x;
    if (y == 2) return x * x;
    if (y == 0.5) return elementary::sqrt(x);
    // For any other binary64 base, such a large exponent must saturate.
    if (ay >= 0x1p64) return (ax > 1) == (y > 0) ? inf : 0;
    const auto l = log_positive(ax);
    const auto p = multiply(l, Split<double>{y, 0});
    if (p.hi > 710) return odd ? -inf : inf;
    if (p.hi < -746) return odd ? -0.0 : 0.0;
    const int n = nearest(p.hi * (32 * inv_ln2));
    const int k = n >> 5;
    const unsigned i = static_cast<unsigned>(n) & 31;
    const double m = backend::math::pow_kernel(p, static_cast<double>(n),
                                                tables::exp_hi[i], tables::exp_lo[i]);
    const double v = k == -1075 && m == 1 && above_half_min(ax, y, p)
        ? std::numeric_limits<double>::denorm_min() : restore_scale(m, k);
    return odd ? -v : v;
}

}  // namespace

template<Real T> T exp(T x) noexcept { return static_cast<T>(exponential(x, false)); }
template<Real T> T expm1(T x) noexcept { return static_cast<T>(exponential(x, true)); }

template<Real T>
T exp2(T x) noexcept {
    if (std::isnan(x)) return x;
    if (x >= 1024) return constants::infinity<T>;
    if (x <= -1075) return T{0};
    const int k = nearest(x);
    const double r = (static_cast<double>(x) - k) * ln2;
    return static_cast<T>(restore_scale(1 + exp_tail(r), k));
}

template<Real T> T log(T x) noexcept { return static_cast<T>(logarithm(x, {1, 0})); }

template<Real T>
T log1p(T x) noexcept {
    if (x == -1) return -constants::infinity<T>;
    if (x < -1) return constants::quiet_nan<T>;
    if (!std::isfinite(x) || x == 0) return x;
    const auto u = sum(1.0, static_cast<double>(x));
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

RADIX_SIMD_UNARY(exp);
RADIX_SIMD_UNARY(expm1);
RADIX_SIMD_UNARY(exp2);
RADIX_SIMD_UNARY(log);
RADIX_SIMD_UNARY(log1p);
RADIX_SIMD_UNARY(log2);
RADIX_SIMD_UNARY(log10);
RADIX_SIMD_BINARY(pow);

}  // namespace radix::elementary
