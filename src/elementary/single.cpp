#include <radix/elementary/dispatch.hpp>
#include "kernels/circular_table.hpp"
#include "kernels/inverse_table.hpp"
#include "kernels/scalar_tables.hpp"
#include "kernels/fused_tables.hpp"
#include "scalar_sign.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>

namespace radix::elementary::detail::single {
namespace {
namespace tables = backend::tables;
namespace grid = backend::scalar;
using backend::math::rounding_bias;
constexpr double ln2 = 0x1.62e42fefa39efp-1;
constexpr double inv_ln2 = 0x1.71547652b82fep+0;

inline double fma_step(double a, double b, double c) noexcept {
#ifdef RADIX_HAS_FMA
    return std::fma(a, b, c);
#else
    return a * b + c;
#endif
}

template<class Fn>
inline float checked(double v, double radius, Fn retry) noexcept {
    const float lo = static_cast<float>(v - radius);
    const float hi = static_cast<float>(v + radius);
    if (std::bit_cast<std::uint32_t>(lo) == std::bit_cast<std::uint32_t>(hi)) return lo;
    return static_cast<float>(retry());
}

// The 1024-cell grid bounds |t| by 0.000339. The cubic remainder
// is below 6e-16. Use the whole biased table word for reconstruction.
template<bool Two>
inline double exponential(double x) noexcept {
    const double code = fma_step(x, Two ? 1024. : 1024. * inv_ln2, rounding_bias);
    const double n = code - rounding_bias;
    const auto bits = std::bit_cast<std::uint64_t>(code);
    const auto head = grid::powers[bits & 1023].biased;
    const double h = std::bit_cast<double>(head + (bits << 42));
    const double t = Two ? (x - n / 1024.) * ln2 : fma_step(-grid::step, n, x);
    const double p = fma_step(t * t, fma_step(1./6, t, .5), t);
    return fma_step(p, h, h);
}

// Interleave rounded cell values and reciprocals, keeping both in one
// cache line. Positive binary32 inputs are normal after widening.
struct LogCell { double inverse, value; };
constexpr auto logs = [] {
    std::array<LogCell, 1024> t{};
    for (int i = 0; i < 1024; ++i)
        t[i] = {grid::inverse[i], grid::natural[i] + backend::grid::tails[i]};
    return t;
}();

inline double log_positive(double x) noexcept {
    const auto word = std::bit_cast<std::uint64_t>(x);
    const auto& cell = logs[(word >> 42) & 1023];
    const auto m = std::bit_cast<double>((word & 0xfffffffffffffULL) | 0x3ff0000000000000ULL);
    const double r = fma_step(m, cell.inverse, -1.);
    const double base = fma_step(static_cast<int>(word >> 52) - 1023, ln2, cell.value);
    const double z = r * r;
    const double t = fma_step(-.25, z, fma_step(1./3, r, -.5));
    return fma_step(z, t, r) + base;
}

template<Functions::Unary Functions::*Member>
inline float logarithm(float x, double arg, double factor) noexcept {
    const auto retry = [=] { return (functions().*Member)(x); };
    constexpr auto inf = 0x7ff0000000000000ULL;
    if (std::bit_cast<std::uint64_t>(arg) - 1 >= inf - 1) return static_cast<float>(retry());
    return checked(log_positive(arg) * factor, 0x1p-40, retry);
}

constexpr double float_rotation_guard = 0x1p-43;
constexpr double float_tangent_guard = 0x1p-42;

template<bool Cos, bool Tan>
float rotate(float x) noexcept {
    const auto retry = [=] { return Cos ? functions().cos(x) : Tan ? functions().tan(x) : functions().sin(x); };
    const double a = std::abs(double(x));
    if (!(a <= 4096.)) return static_cast<float>(retry());
    const double code = fma_step(a, 0x1.45f306dc9c883p+7, rounding_bias);
    const double n = code - rounding_bias;
    const auto phase = std::bit_cast<std::uint64_t>(code) + (Cos ? 256 : 0);
    const auto& cell = tables::rotations[phase & 511];
    // At most 20 bits in n. The high pi/512 product is exact.
    const double t = fma_step(n, -0x1.0b4611a626331p-42, a - n * 0x1.921fb544p-8);
    const double z = t * t;
    const double s = cell.sine.hi, c = cell.cosine.hi;
    if constexpr (Tan) {
        // Divide both rotation components by cos(t). The same small
        // tangent supplies numerator and denominator, including at poles.
        const double r = fma_step(t * z, fma_step(z, 2./15, 1./3), t);
        const double p = fma_step(c, r, s), q = fma_step(-s, r, c);
        if (std::abs(q) < 0x1p-20) return static_cast<float>(retry());
        const double inv = 1. / q;
        const double v = toggle_sign(p * inv, x, 0);
        return checked(v, (1. + std::abs(v)) * (float_tangent_guard * std::abs(inv)), retry);
    }
    // Degree four in t, with |t| <= pi/1024. The omitted fifth
    // order term is below 2.3e-15 even for a unit slope.
    const double tail = fma_step(t * (-1./6), c, s * fma_step(z, 1./24, -.5));
    const double p = fma_step(z, tail, fma_step(c, t, s));
    return checked(toggle_sign(p, Cos ? 0. : x, phase >> 9), float_rotation_guard, retry);
}

// The first cell starts at zero. Subsequent asin cells halve their
// widths as the singularity approaches. Use the first five terms of
// the existing degree-nine expansion and recheck uncertain endpoints.
inline double arc(double x, const tables::InverseCell& cell, double base) noexcept {
    const double t = x - cell.center;
    const double z = t * t;
    const auto* c = cell.tail;
    const double p = fma_step(z, fma_step(t, c[3], c[2]), fma_step(t, c[1], c[0]));
    return fma_step(z, p, fma_step(t, cell.slope.hi, base));
}

constexpr double float_atan_guard = 0x1p-38;
constexpr double pi = 0x1.921fb54442d18p+1;
template<bool Cos>
inline float inverse(float x) noexcept {
    const double a = std::abs(double(x));
    const auto retry = [=] { return Cos ? functions().acos(x) : functions().asin(x); };
    if (!(a <= 0x1.f8p-1)) return static_cast<float>(retry());
    const auto index = (0x3ff0000000000000ULL - std::bit_cast<std::uint64_t>(1. - a)) >> 46;
    const auto& cell = tables::asin_cells[index];
    const double v = copy_sign(arc(a, cell, cell.value.hi), x);
    return checked(Cos ? pi / 2 - v : v, 0x1p-38, retry);
}
}  // namespace

float exp2(float x) noexcept {
    if (!(std::abs(x) <= 126)) return static_cast<float>(functions().exp2(x));
    const double v = exponential<true>(x);
    return checked(v, v * 0x1p-43, [=] { return functions().exp2(x); });
}
float expm1(float x) noexcept {
    if (!(std::abs(x) <= 87)) return static_cast<float>(functions().expm1(x));
    const double v = exponential<false>(x);
    return checked(v - 1., (1. + v) * 0x1p-43, [=] { return functions().expm1(x); });
}

float log2(float x) noexcept { return logarithm<&Functions::log2>(x, x, inv_ln2); }
float log1p(float x) noexcept { return logarithm<&Functions::log1p>(x, 1. + x, 1.); }

float pow(float x, float y) noexcept {
    const auto retry = [=] { return functions().pow(x, y); };
    if (x > 0 && std::isfinite(x) && std::abs(y) <= 128) {
        const double p = log_positive(x) * y;
        if (std::abs(p) <= 87) {
            const double v = exponential<false>(p);
            return checked(v, v * ((1. + std::abs(double(y))) * 0x1p-40), retry);
        }
    }
    return static_cast<float>(retry());
}

float sin(float x) noexcept { return rotate<false, false>(x); }
float cos(float x) noexcept { return rotate<true, false>(x); }
float tan(float x) noexcept { return rotate<false, true>(x); }
float asin(float x) noexcept { return inverse<false>(x); }
float acos(float x) noexcept { return inverse<true>(x); }

float atan(float x) noexcept {
    const auto a = std::abs(double(x));
    const auto index = (std::bit_cast<std::uint64_t>(1. + a) >> 46) - (1023u << 6);
    if (index >= 256) return static_cast<float>(functions().atan(x));
    const auto& cell = tables::direct_cells[index];
    const double v = arc(a, cell, cell.value.hi);
    return checked(copy_sign(v, x), float_atan_guard, [=] { return functions().atan(x); });
}

float atan2(float y, float x) noexcept {
    const double a = std::abs(double(y)), b = std::abs(double(x));
    const auto retry = [=] { return functions().atan2(y, x); };
    if (a == 0 || b == 0 || !std::isfinite(a + b)) return static_cast<float>(retry());
    const double ratio = std::min(a, b) / std::max(a, b);
    const auto index = static_cast<unsigned>(ratio * 128);
    const auto phase = static_cast<unsigned>(a > b) + 2 * static_cast<unsigned>(x < 0);
    const auto base = tables::atan_values[4 * index + phase].hi;
    const auto t = arc(ratio, tables::atan_cells[index], base);
    return checked(copy_sign(t, y), 0x1p-38, retry);
}

}  // namespace radix::elementary::detail::single
