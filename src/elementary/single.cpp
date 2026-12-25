#include <radix/elementary/dispatch.hpp>
#include "kernels/circular_table.hpp"
#include "kernels/log_tables.hpp"

#include <bit>
#include <cmath>
#include <cstdint>

namespace radix::elementary::detail::single {
namespace {
namespace tables = backend::tables;
using backend::math::rounding_bias;

// A binary32 midpoint is much farther from the next binary32 midpoint
// than the error of a short binary64 approximation. Require identical
// endpoint bits, including the sign of zero. Ambiguity and out-of-domain
// arguments always use the original adaptive binary64 implementation.
template<class Fn>
inline float checked(double v, double radius, Fn retry) noexcept {
    const float lo = static_cast<float>(v - radius);
    const float hi = static_cast<float>(v + radius);
    if (std::bit_cast<std::uint32_t>(lo) == std::bit_cast<std::uint32_t>(hi)) return lo;
    return static_cast<float>(retry());
}

// Reuse the 32 power cells. |t| <= .01084, so the omitted degree-seven
// term is below 4e-18. Splitting ln2 keeps both leading products exact.
template<bool Two>
inline double exponential(double x) noexcept {
    const double code = x * (Two ? 32. : 0x1.71547652b82fep+5) + rounding_bias;
    const double n = code - rounding_bias;
    const auto bits = std::bit_cast<std::uint64_t>(code);
    const auto cell = bits & 31;
    const auto shift = (bits ^ cell) << 47;
    const double t = Two ? (x - n / 32.) * 0x1.62e42fefa39efp-1
        : (x - n * (tables::ln2_hi / 32.)) - n * (tables::ln2_lo / 32.);
    const double z = t * t;
    const double poly = (1. + t) + z * ((.5 + t * (1. / 6)) +
        z * ((1. / 24 + t * (1. / 120)) + z * (1. / 720)));
    const auto word = std::bit_cast<std::uint64_t>(tables::exp_hi[cell]);
    return std::bit_cast<double>(word + shift) * poly;
}

template<bool Cos, bool Tan>
float rotate(float x) noexcept {
    const auto retry = [=] { return Cos ? functions().cos(x) : Tan ? functions().tan(x) : functions().sin(x); };
    const double a = std::abs(double(x));
    if (!(a <= 4096.)) return static_cast<float>(retry());
    const double code = a * 0x1.45f306dc9c883p+7 + rounding_bias;
    const double n = code - rounding_bias;
    const auto phase = std::bit_cast<std::uint64_t>(code) + (Cos ? 256 : 0);
    const auto& cell = tables::rotations[phase & 511];
    // At most 20 bits in n. The high pi/512 product is exact.
    const double t = (a - n * 0x1.921fb544p-8) - n * 0x1.0b4611a626331p-42;
    const double z = t * t;
    const double s = t * (1. + z * (-1. / 6 + z * (1. / 120)));
    const double c = 1. + z * (-.5 + z * (1. / 24));
    const double p = cell.sine.hi * c + cell.cosine.hi * s;
    // |t| <= pi/1024. The first omitted cosine term is below 2e-18.
    if constexpr (Tan) {
        const double q = cell.cosine.hi * c - cell.sine.hi * s;
        if (std::abs(q) < 0x1p-20) return static_cast<float>(retry());
        const double v = (x < 0 ? -p : p) / q;
        return checked(v, (1. + std::abs(v)) * 0x1p-42 / std::abs(q), retry);
    }
    const bool negate = ((phase >> 9) & 1) != 0;
    return checked(negate != (!Cos && x < 0) ? -p : p, 0x1p-43, retry);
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

float sin(float x) noexcept { return rotate<false, false>(x); }
float cos(float x) noexcept { return rotate<true, false>(x); }
float tan(float x) noexcept { return rotate<false, true>(x); }

}  // namespace radix::elementary::detail::single
