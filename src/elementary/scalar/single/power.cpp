#include "small.hpp"
#include "elementary/tables/scalar_tables.hpp"
#include "core/backend/tables/fused_tables.hpp"

#include <array>

namespace radix::elementary::detail::single {
namespace {
namespace grid = backend::scalar;
constexpr double ln2 = 0x1.62e42fefa39efp-1;
constexpr double inv_ln2 = 0x1.71547652b82fep+0;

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
constexpr double exponent_unit = float_log_guard * 0x1p53;
static_assert(float_exp_guard * 0x1.01p53 + 1 < exp_margin);
// Add |y| times the propagated log error. The window is affine in
// |y|, with room for a truncated unit and the scaled radius at 128.
static_assert(float_power_guard * 0x1.01p53 + 1 < exp_margin + 128 * exponent_unit);

// Replace the cubic term by its best linear approximation on [-R,R].
// t^3 - 3R^2*t/4 has peak magnitude R^3/4.
constexpr double float_exp_radius = 0x1.64840e1719f80p-12;
constexpr double linear = 1. + float_exp_radius * float_exp_radius / 8;

enum class Exponent { natural, binary, minus_one, power };

template <Exponent Kind, class Fn>
RADIX_KERNEL_INLINE float exponential(double x, Fn retry, double factor = 1.) noexcept {
    constexpr bool power = Kind == Exponent::power;
    constexpr bool two = Kind == Exponent::binary || power;
    // pow combines y*log2(x) with both the index calculation and the
    // residual, avoiding an intermediate product on machines with FMA.
    // At this exponent an increment of one in the low bits denotes
    // 1/1024. Adding and subtracting the bias leaves n/1024 directly.
    constexpr double bias = two ? rounding_bias * 0x1p-10 : rounding_bias;
    const double code = power ? fma_step(x, factor, bias)
                        : two ? x + bias
                              : fma_step(x, 1024. * inv_ln2, bias);
    const double n = code - bias;
    if constexpr (power) {
        // When n rounds to -126 the remainder may be negative.
        // Subnormal outputs use a different midpoint spacing.
        if (std::abs(n) >= 126) return retry();
    }
    const auto bits = std::bit_cast<std::uint64_t>(code);
    const double h = std::bit_cast<double>(powers[bits & 1023] + (bits << 42));
    const double t = power ? fma_step(x, factor, -n) : two ? x - n : fma_step(-grid::step, n, x);
    constexpr double slope = two ? ln2 : 1.;
    const double p = t * fma_step(.5 * slope * slope, t, linear * slope);
    if constexpr (Kind == Exponent::minus_one) {
        // Subtracting one can round at a much coarser spacing than h.
        return checked(fma_step(h, p, h) - 1., (1. + h) * float_exp_guard, retry);
    }
    auto margin = exp_margin;
    if constexpr (power) margin += static_cast<unsigned>(std::abs(factor) * exponent_unit);
    return checked_normal(fma_step(h, p, h), margin, retry);
}

// log1p widens 1 + x before reduction and keeps all ten index bits.
struct LogCell {
    double inverse, value;
};
alignas(64) constexpr auto logs = [] {
    std::array<LogCell, 1024> out{};
    for (unsigned i = 0; i < out.size(); ++i)
        out[i] = {grid::inverse[i], grid::natural[i] + backend::grid::tails[i]};
    return out;
}();

RADIX_KERNEL_INLINE double log_positive(double x) noexcept {
    const auto word = std::bit_cast<std::uint64_t>(x);
    const auto& cell = logs[(word >> 42) & 1023];
    const auto m = std::bit_cast<double>((word & 0xfffffffffffffULL) | 0x3ff0000000000000ULL);
    const double r = fma_step(m, cell.inverse, -1.);
    const double k = static_cast<int>(word >> 52) - 1023;
    const double base = fma_step(k, ln2, cell.value);
    return fma_step(r, fma_step(fma_step(1. / 3, r, -.5), r, 1.), base);
}

// A normal binary32 mantissa is an integer multiple of 2^-23.
// Fold that scale and the exponent bias into each cell. Form the
// narrowing interval before the final FMA, in parallel with the cubic.
enum class Base { natural, binary, decimal };

template <Base B>
constexpr double log_scale = B == Base::binary    ? inv_ln2
                             : B == Base::decimal ? grid::scale
                                                  : 1.;
template <Base B> constexpr double log_step = B == Base::binary ? 1. : ln2 * log_scale<B>;

struct ReducedPair {
    std::array<double, 2> factors, offsets;
};
// Each pair of mantissa bins shares the second bin's reciprocal.
// Project the fourth-order term onto the quadratic to retain the
// absolute error budget of the narrower log1p grid.
constexpr double log_normal_radius = 0x1.e880000000000p-10;
constexpr double log_quadratic = -.5 - (5. / 24) * log_normal_radius * log_normal_radius;

template <Base B>
alignas(64) constexpr auto log_heads = [] {
    std::array<ReducedPair, 512> out{};
    for (unsigned j = 0; j < out.size(); ++j) {
        const unsigned i = j * 2 + 1;
        const auto v = B == Base::binary    ? grid::binary[i] + grid::binary_low[i]
                       : B == Base::decimal ? grid::decimal[i] + grid::decimal_low[i]
                                            : grid::natural[i] + backend::grid::tails[i];
        out[j] = {{grid::inverse[i] * 0x1p-23, log_step<B> * 0x1p-23},
                  {grid::inverse[i] - 1., v - 127. * log_step<B>}};
    }
    return out;
}();

// pow carries the unrounded log2 into the product with its exponent.
template <Base B, bool Wide = false, class Fn>
RADIX_KERNEL_INLINE auto log_normal(float x, Fn retry) noexcept {
    const auto word = std::bit_cast<std::uint32_t>(x);
    const auto& cell = log_heads<B>[(word >> 14) & 511];
    constexpr double scale = log_scale<B>;
#ifdef RADIX_HAS_FMA
    const auto raw = _mm_castps_si128(_mm_set1_ps(x));
    // Both fields can be scaled by the table, without shifting the
    // biased exponent or unpacking the two lanes.
    const auto fields = _mm_and_si128(raw, _mm_set_epi32(0, 0, 0x7f800000, 0x7fffff));
    const auto values = _mm_fmadd_pd(_mm_cvtepi32_pd(fields), std::bit_cast<__m128d>(cell.factors),
                                     std::bit_cast<__m128d>(cell.offsets));
    const auto r = _mm_unpacklo_pd(values, values);
    const auto slope = _mm_fmadd_pd(_mm_set1_pd(scale / 3), r, _mm_set1_pd(log_quadratic * scale));
    const auto p = _mm_fmadd_pd(slope, r, _mm_set1_pd(scale));
    if constexpr (Wide)
        return _mm_cvtsd_f64(_mm_fmadd_sd(r, p, _mm_unpackhi_pd(values, values)));
    else {
        const auto interval =
            _mm_add_pd(_mm_unpackhi_pd(values, values), _mm_set_pd(float_log_guard, -float_log_guard));
        const auto pair = _mm_cvtpd_ps(_mm_fmadd_pd(r, p, interval));
        const float lo = _mm_cvtss_f32(pair);
        const float hi = _mm_cvtss_f32(_mm_shuffle_ps(pair, pair, _MM_SHUFFLE(1, 1, 1, 1)));
        if (lo != hi) return retry();
        return lo;
    }
#else
    const auto r = (word & 0x7fffff) * cell.factors[0] + cell.offsets[0];
    const auto base = (word & 0x7f800000) * cell.factors[1] + cell.offsets[1];
    const auto p = (scale / 3 * r + log_quadratic * scale) * r + scale;
    if constexpr (Wide)
        return r * p + base;
    else
        return checked(r * p + base, float_log_guard, retry);
#endif
}

template <Functions::Unary Functions::* Member, bool Binary = false>
RADIX_KERNEL_INLINE float logarithm(float x) noexcept {
    const auto retry = [=] { return fallback_single<Member>(x); };
    constexpr auto kind = Binary                        ? small::Series::binary
                          : Member == &Functions::log10 ? small::Series::decimal
                                                        : small::Series::natural;
    const bool near = Member == &Functions::log1p ? std::abs(x) <= small::log_radius : small::near_one(x);
    if (near) return small::series<kind, Member>(x);
    if constexpr (Member == &Functions::log1p) {
        const double arg = 1. + x;
        constexpr auto inf = 0x7ff0000000000000ULL;
        if (std::bit_cast<std::uint64_t>(arg) - 1 >= inf - 1) return retry();
        return checked(log_positive(arg), float_log_guard, retry);
    } else {
        if (std::bit_cast<std::uint32_t>(x) - 0x00800000u >= 0x7f000000u) return retry();
        constexpr auto base = Binary                        ? Base::binary
                              : Member == &Functions::log10 ? Base::decimal
                                                            : Base::natural;
        return log_normal<base>(x, retry);
    }
}
} // namespace

float exp(float x) noexcept {
    const auto retry = [=] { return fallback_single<&Functions::exp>(x); };
    if ((std::bit_cast<std::uint32_t>(x) << 1) > (std::bit_cast<std::uint32_t>(87.f) << 1)) return retry();
    return exponential<Exponent::natural>(x, retry);
}

float exp2(float x) noexcept {
    const auto retry = [=] { return fallback_single<&Functions::exp2>(x); };
    if ((std::bit_cast<std::uint32_t>(x) << 1) > (std::bit_cast<std::uint32_t>(126.f) << 1)) return retry();
    return exponential<Exponent::binary>(x, retry);
}

float expm1(float x) noexcept {
    const auto retry = [=] { return fallback_single<&Functions::expm1>(x); };
    if (small::outside_grid(x, 87.f, small::log_radius))
        return small::series<small::Series::expm1, &Functions::expm1>(x);
    return exponential<Exponent::minus_one>(x, retry);
}

float log(float x) noexcept {
    return logarithm<&Functions::log>(x);
}
float log10(float x) noexcept {
    return logarithm<&Functions::log10>(x);
}
float log2(float x) noexcept {
    return logarithm<&Functions::log2, true>(x);
}
float log1p(float x) noexcept {
    return logarithm<&Functions::log1p>(x);
}

float pow(float x, float y) noexcept {
    const auto retry = [=] { return fallback_single<&Functions::pow>(x, y); };
    const auto word = std::bit_cast<std::uint32_t>(x);
    if (word - 0x00800000u < 0x7f000000u && std::abs(y) <= 128) {
        const double u = log_normal<Base::binary, true>(x, retry);
        return exponential<Exponent::power>(u, retry, y);
    }
    return retry();
}

} // namespace radix::elementary::detail::single
