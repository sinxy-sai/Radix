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

// Keep only the biased heads. A binary32 result needs neither the
// second word nor the degree-four correction used by the double kernel.
alignas(64) constexpr auto powers = [] {
    std::array<std::uint64_t, 1024> out{};
    for (unsigned i = 0; i < out.size(); ++i) out[i] = grid::powers[i].biased;
    return out;
}();

constexpr double float_exp_guard = 0x1p-38;
constexpr double float_log_guard = 0x1p-39;
constexpr double float_power_guard = float_exp_guard + 128 * float_log_guard;
// Relative error times 2^53 bounds the distance in binary64 spacings.
// Include slack for converting a bound on the scaled head to one on v.
constexpr unsigned exp_margin = 1u << 16;
constexpr unsigned pow_margin = 1u << 22;
static_assert(float_exp_guard * 0x1.01p53 < exp_margin);
static_assert(float_power_guard * 0x1.01p53 < pow_margin);

// Replace the cubic term by its best linear approximation on [-R,R].
// t^3 - 3R^2*t/4 has peak magnitude R^3/4.
constexpr double float_exp_radius = 0x1.64840e1719f80p-12;
constexpr double linear = 1. + float_exp_radius * float_exp_radius / 8;

enum class Exponent { natural, binary, minus_one, power };

template<Exponent Kind, class Fn>
inline float exponential(double x, Fn retry) noexcept {
    constexpr bool two = Kind == Exponent::binary || Kind == Exponent::power;
    // At this exponent an increment of one in the low bits denotes
    // 1/1024. Adding and subtracting the bias leaves n/1024 directly.
    constexpr double bias = two ? rounding_bias * 0x1p-10 : rounding_bias;
    const double code = two ? x + bias : fma_step(x, 1024. * inv_ln2, bias);
    const auto bits = std::bit_cast<std::uint64_t>(code);
    const double h = std::bit_cast<double>(powers[bits & 1023] + (bits << 42));
    const double n = code - bias;
    const double t = two ? x - n : fma_step(-grid::step, n, x);
    constexpr double slope = two ? ln2 : 1.;
    const double p = t * fma_step(.5 * slope * slope, t, linear * slope);
    if constexpr (Kind == Exponent::minus_one) {
        // Subtracting one can round at a much coarser spacing than h.
        return checked(fma_step(h, p, h) - 1., (1. + h) * float_exp_guard, retry);
    }
    // All candidate outputs are normal in binary32. The discarded
    // 29 bits put the midpoint at 2^28. Allow 2^16 binary64 spacings
    // for the relative error, or 2^22 for propagated pow errors.
    const double v = fma_step(h, p, h);
    constexpr unsigned half = 1u << 28;
    constexpr unsigned margin = Kind == Exponent::power ? pow_margin : exp_margin;
    const unsigned low = static_cast<unsigned>(std::bit_cast<std::uint64_t>(v)) & (2 * half - 1);
    if (low - half + margin > 2 * margin) return static_cast<float>(v);
    return static_cast<float>(retry());
}

// Use base-2 coordinates for log2 and pow so that the exponent is
// added exactly as an integer. The same cells also serve ln and log10.
struct LogCell { double inverse, value; };
template<bool Binary>
alignas(64) constexpr auto logs = [] {
    std::array<LogCell, 1024> out{};
    for (unsigned i = 0; i < out.size(); ++i)
        out[i] = {grid::inverse[i], Binary ? grid::binary[i] + grid::binary_low[i]
                                            : grid::natural[i] + backend::grid::tails[i]};
    return out;
}();

template<bool Binary>
inline double log_positive(double x) noexcept {
    const auto word = std::bit_cast<std::uint64_t>(x);
    const auto& cell = logs<Binary>[(word >> 42) & 1023];
    const auto m = std::bit_cast<double>((word & 0xfffffffffffffULL) | 0x3ff0000000000000ULL);
    const double r = fma_step(m, cell.inverse, -1.);
    const double k = static_cast<int>(word >> 52) - 1023;
    const double base = Binary ? k + cell.value : fma_step(k, ln2, cell.value);
    constexpr double scale = Binary ? inv_ln2 : 1.;
    const double t = fma_step(scale/3, r, -.5*scale);
    return fma_step(r, fma_step(t, r, scale), base);
}

template<Functions::Unary Functions::*Member, bool Binary = false>
inline float logarithm(float x, double arg, double factor) noexcept {
    const auto retry = [=] { return (functions().*Member)(x); };
    constexpr auto inf = 0x7ff0000000000000ULL;
    if (std::bit_cast<std::uint64_t>(arg) - 1 >= inf - 1) return static_cast<float>(retry());
    return checked(log_positive<Binary>(arg) * factor, float_log_guard, retry);
}

constexpr double float_rotation_guard = 0x1p-39;
constexpr double float_tangent_guard = 0x1p-38;
constexpr double angle_radius = 0x1.9652bd3c36113p-9;  // 0.0031

// Approximate t^4 by (5/6) R^2 t^2. The maximum absolute residual
// is at most 25 R^4/144. Fold it into the existing quadratic term.
struct Rotation { double s, c, c2, c3; };
alignas(64) constexpr auto rotations = [] {
    std::array<Rotation, 512> values{};
    constexpr double second = -.5 + (5./144) * angle_radius * angle_radius;
    for (unsigned i = 0; i < values.size(); ++i) {
        const auto [s, c] = tables::rotations[i];
        values[i] = {s.hi, c.hi, second * s.hi, -c.hi/6};
    }
    return values;
}();

template<bool Cos, bool Tan>
float rotate(float x) noexcept {
    const auto retry = [=] { return Cos ? functions().cos(x) : Tan ? functions().tan(x) : functions().sin(x); };
    const double a = std::abs(double(x));
    if (!(a <= 4096.)) return static_cast<float>(retry());
    const double code = fma_step(a, 0x1.45f306dc9c883p+7, rounding_bias);
    const double n = code - rounding_bias;
    const auto phase = std::bit_cast<std::uint64_t>(code) + (Cos ? 256 : 0);
    const auto& cell = rotations[phase & 511];
    const double t = fma_step(n, -0x1.921fb54442d18p-8, a);
    const double z = t * t;
    const double s = cell.s, c = cell.c;
    if constexpr (Tan) {
        // Divide both rotation components by cos(t). The same small
        // tangent supplies numerator and denominator, including at poles.
        const double r = fma_step(t * z, fma_step(z, 2./15, 1./3), t);
        const double p = fma_step(c, r, s), q = fma_step(-s, r, c);
        if (std::abs(q) < 0x1p-20) return static_cast<float>(retry());
        const double v = toggle_sign(p / q, x, 0);
        const double scale = 1. + std::abs(v);
        return checked(v, scale * (float_tangent_guard * scale), retry);
    }
    const double tail = fma_step(t, cell.c3, cell.c2);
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

float exp(float x) noexcept {
    const auto retry = [=] { return functions().exp(x); };
    if (!(std::abs(x) <= 87)) return static_cast<float>(retry());
    return exponential<Exponent::natural>(x, retry);
}

float exp2(float x) noexcept {
    const auto retry = [=] { return functions().exp2(x); };
    if (!(std::abs(x) <= 126)) return static_cast<float>(retry());
    return exponential<Exponent::binary>(x, retry);
}

float expm1(float x) noexcept {
    const auto retry = [=] { return functions().expm1(x); };
    if (!(std::abs(x) <= 87)) return static_cast<float>(retry());
    return exponential<Exponent::minus_one>(x, retry);
}

float log(float x) noexcept { return logarithm<&Functions::log>(x, x, 1.); }
float log10(float x) noexcept { return logarithm<&Functions::log10>(x, x, grid::scale); }
float log2(float x) noexcept { return logarithm<&Functions::log2, true>(x, x, 1.); }
float log1p(float x) noexcept { return logarithm<&Functions::log1p>(x, 1. + x, 1.); }

float pow(float x, float y) noexcept {
    const auto retry = [=] { return functions().pow(x, y); };
    const auto word = std::bit_cast<std::uint32_t>(x);
    if (word - 1 < 0x7f7fffffu && std::abs(y) <= 128) {
        const double p = log_positive<true>(x) * y;
        if (std::abs(p) <= 126) return exponential<Exponent::power>(p, retry);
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
