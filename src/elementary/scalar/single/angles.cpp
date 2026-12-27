#include "small.hpp"
#include "elementary/tables/circular_table.hpp"
#include "elementary/tables/inverse_table.hpp"
#include "elementary/tables/tangent_table.hpp"

#include <algorithm>
#include <array>

namespace radix::elementary::detail::single {
namespace {
namespace tables = backend::tables;

inline std::uint32_t sign_bit(float x) noexcept {
    return std::bit_cast<std::uint32_t>(x) & 0x80000000u;
}

constexpr double float_rotation_guard = 0x1p-39;
constexpr double float_tangent_guard = 0x1p-38;
constexpr double angle_radius = 0x1.9652bd3c36113p-9; // 0.0031

// Approximate t^4 by (5/6) R^2 t^2. The maximum absolute residual
// is at most 25 R^4/144. Fold it into the existing quadratic term.
struct Rotation {
    double s, c, c2, c3;
};
alignas(64) constexpr auto rotations = [] {
    std::array<Rotation, 512> values{};
    constexpr double second = -.5 + (5. / 144) * angle_radius * angle_radius;
    for (unsigned i = 0; i < values.size(); ++i) {
        const auto [s, c] = tables::rotations[i];
        values[i] = {s.hi, c.hi, second * s.hi, -c.hi / 6};
    }
    return values;
}();

template <bool Cos, bool Tan> float rotate(float x) noexcept {
    const auto retry = [=] {
        return fallback_single<Cos ? &Functions::cos : Tan ? &Functions::tan : &Functions::sin>(x);
    };
    const double a = std::abs(double(x));
    if constexpr (!Cos) {
        if (small::outside_grid(x, 4096.f))
            return small::odd<Tan ? small::Odd::tan : small::Odd::sin,
                              Tan ? &Functions::tan : &Functions::sin>(x);
    } else if (!(a <= 4096.))
        return retry();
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
        const double r = fma_step(t * z, fma_step(z, 2. / 15, 1. / 3), t);
        const double p = fma_step(c, r, s), q = fma_step(-s, r, c);
        if (std::abs(q) < 0x1p-20) return static_cast<float>(retry());
        const double v = p / q;
        const double scale = 1. + std::abs(v);
        return checked(v, scale * (float_tangent_guard * scale), retry, sign_bit(x));
    }
    const double tail = fma_step(t, cell.c3, cell.c2);
    const double p = fma_step(z, tail, fma_step(c, t, s));
    const auto quadrant = static_cast<std::uint32_t>((phase >> 9) & 1) << 31;
    return checked(p, float_rotation_guard, retry, quadrant ^ (Cos ? 0u : sign_bit(x)));
}

// Six coefficients and both endpoints of the shifted constant fit
// in one cache line. The direct tangent uses the displacement from
// angle reduction. The inverse functions use the stored center.
struct alignas(64) Series5 {
    std::array<double, 2> value, even, odd;
    double slope, center{};
};

constexpr double tangent_reduction_guard = 0x1p-38;
constexpr double tangent_series_guard = 0x1p-49;
// Mirror every other double tangent cell. An interval spanning
// [-1,1] makes cells adjacent to a pole retry with a sine/cosine quotient.
constexpr auto tangents = [] {
    std::array<Series5, 512> out{};
    for (unsigned j = 0; j < out.size(); ++j) {
        const auto k = j <= 256 ? j : 512 - j;
        if (k > (std::size(tables::tangent_cells) + 1) / 2) {
            out[j].value = {-1., 1.};
        } else if (k == 0) {
            out[j] = {{-tangent_reduction_guard, tangent_reduction_guard}, {}, {1. / 3, 2. / 15}, 1.};
        } else {
            const auto& c = tables::tangent_cells[2 * k - 2];
            const double s = j <= 256 ? 1. : -1.;
            const auto p = 1. + c.value.hi;
            const auto w = p * p;
            const auto r = w * (tangent_reduction_guard + tangent_series_guard * w * w * p);
            const auto base = s * c.value.hi;
            out[j] = {
                {base - r, base + r}, {s * c.tail[0], s * c.tail[2]}, {c.tail[1], c.tail[3]}, c.slope.hi};
        }
    }
    return out;
}();

RADIX_COLD float tangent_retry(float x) noexcept {
    return rotate<false, true>(x);
}

// One cache line holds a degree-five polynomial and both endpoints
// of its constant term. The same FMAs evaluate the two enclosures.
template <class Retry>
RADIX_KERNEL_INLINE float series5(const Series5& c, double displacement, Retry retry,
                                  std::uint32_t sign = 0) noexcept {
#ifdef RADIX_HAS_FMA
    const auto t = _mm_set1_pd(displacement), z = _mm_mul_pd(t, t);
    const auto coeff = _mm_fmadd_pd(t, std::bit_cast<__m128d>(c.odd), std::bit_cast<__m128d>(c.even));
    const auto head = _mm_fmadd_pd(t, _mm_set1_pd(c.slope), std::bit_cast<__m128d>(c.value));
    const auto tail = _mm_fmadd_sd(z, _mm_unpackhi_pd(coeff, coeff), coeff);
    const auto pair = _mm_cvtpd_ps(_mm_fmadd_pd(z, _mm_unpacklo_pd(tail, tail), head));
    const float lo = _mm_cvtss_f32(pair);
    const float hi = _mm_cvtss_f32(_mm_shuffle_ps(pair, pair, _MM_SHUFFLE(1, 1, 1, 1)));
#else
    const double t = displacement, z = t * t;
    const auto tail = z * (c.even[1] + t * c.odd[1]) + (c.even[0] + t * c.odd[0]);
    const auto lo = static_cast<float>((c.value[0] + c.slope * t) + z * tail);
    const auto hi = static_cast<float>((c.value[1] + c.slope * t) + z * tail);
#endif
    if (lo == hi) return std::bit_cast<float>(std::bit_cast<std::uint32_t>(lo) ^ sign);
    return retry();
}

RADIX_KERNEL_INLINE float tangent(float x) noexcept {
    if (small::outside_grid(x, 4096.f)) return small::odd<small::Odd::tan, &Functions::tan>(x);
    const double code = fma_step(x, 0x1.45f306dc9c883p+7, rounding_bias);
    const double displacement = fma_step(code - rounding_bias, -0x1.921fb54442d18p-8, x);
    const auto& c = tangents[std::bit_cast<std::uint64_t>(code) & 511];
    return series5(c, displacement, [=] { return tangent_retry(x); });
}

// The atan2 table shares a single polynomial across four shifted
// constants. Keep the existing layout to avoid duplicating the tails.
RADIX_KERNEL_INLINE double arc(double x, const tables::SeriesCell& cell, double base) noexcept {
    const double t = x - cell.center;
    const double z = t * t;
    const auto& c = cell.tail;
    const double p = fma_step(z, fma_step(t, c[3], c[2]), fma_step(t, c[1], c[0]));
    return fma_step(z, p, fma_step(t, cell.slope.hi, base));
}

constexpr double float_atan_guard = 0x1p-38;
constexpr double float_inverse_guard = 0x1p-38;

constexpr Series5 arc_cell(const tables::SeriesCell& cell, double base, double guard) {
    return {{base - guard, base + guard},
            {cell.tail[0], cell.tail[2]},
            {cell.tail[1], cell.tail[3]},
            cell.slope.hi,
            cell.center};
}

template <bool Cos>
constexpr auto inverse_cells = [] {
    std::array<Series5, std::size(tables::asin_cells) * (Cos ? 2 : 1)> out{};
    for (std::size_t j = 0; j < out.size(); ++j) {
        const auto& c = tables::asin_cells[Cos ? j / 2 : j];
        const double base = Cos ? tables::acos_values[j].hi : c.value.hi;
        out[j] = arc_cell(c, base, float_inverse_guard);
    }
    return out;
}();

constexpr auto direct_atan = [] {
    std::array<Series5, std::size(tables::direct_cells)> out{};
    for (std::size_t i = 0; i < out.size(); ++i) {
        const auto& c = tables::direct_cells[i];
        out[i] = arc_cell(c, c.value.hi, float_atan_guard);
    }
    return out;
}();

template <bool Cos> inline float inverse(float x) noexcept {
    const double a = std::abs(double(x));
    const auto retry = [=] { return fallback_single<Cos ? &Functions::acos : &Functions::asin>(x); };
    if constexpr (!Cos) {
        if (small::outside_grid(x, 0x1.f8p-1f)) return small::odd<small::Odd::asin, &Functions::asin>(x);
    } else if (!(a <= 0x1.f8p-1))
        return retry();
    const auto index = (0x3ff0000000000000ULL - std::bit_cast<std::uint64_t>(1. - a)) >> 46;
    const auto& c = inverse_cells<Cos>[Cos ? 2 * index + (sign_bit(x) >> 31) : index];
    if constexpr (Cos) return std::abs(series5(c, a - c.center, retry));
    return series5(c, a - c.center, retry, sign_bit(x));
}
} // namespace

float sin(float x) noexcept {
    return rotate<false, false>(x);
}
float cos(float x) noexcept {
    return rotate<true, false>(x);
}
float tan(float x) noexcept {
    return tangent(x);
}
float asin(float x) noexcept {
    return inverse<false>(x);
}
float acos(float x) noexcept {
    return inverse<true>(x);
}

float atan(float x) noexcept {
    // 1 + |x| must remain below 16 for the 256-cell grid.
    if (small::outside_grid(x, 0x1.dffffep+3f)) return small::odd<small::Odd::atan, &Functions::atan>(x);
    const auto a = std::abs(double(x));
    const auto index = (std::bit_cast<std::uint64_t>(1. + a) >> 46) - (1023u << 6);
    const auto& c = direct_atan[index];
    return series5(c, a - c.center, [=] { return fallback_single<&Functions::atan>(x); }, sign_bit(x));
}

float atan2(float y, float x) noexcept {
    const double a = std::abs(double(y)), b = std::abs(double(x));
    const auto retry = [=] { return fallback_single<&Functions::atan2>(y, x); };
    // Exclude zeros and nonfinite numbers with unsigned range tests.
    // They require the full quadrant rules, including the sign of zero.
    const auto ordinary = [](float v) {
        return (std::bit_cast<std::uint32_t>(v) & 0x7fffffffu) - 1 < 0x7f7fffffu;
    };
    if (!ordinary(x) || !ordinary(y)) return static_cast<float>(retry());
#ifdef RADIX_HAS_FMA
    using Ops = backend::math::Fused;
    const double ratio = Ops::minimum(a, b) / Ops::maximum(a, b);
#else
    const double ratio = std::min(a, b) / std::max(a, b);
#endif
    const auto index = static_cast<int>(ratio * 128.);
    const auto phase = static_cast<unsigned>(a > b) | (sign_bit(x) >> 30);
    const auto base = tables::atan_values[4 * index + phase].hi;
    const auto t = arc(ratio, tables::atan_cells[index], base);
    return checked(std::abs(t), float_inverse_guard, retry, sign_bit(y));
}

} // namespace radix::elementary::detail::single
