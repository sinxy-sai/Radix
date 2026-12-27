#include "elementary/kernels/fma_ops.hpp"
#include "elementary/tables/hyperbolic_series.hpp"
#include "extended_dispatch.hpp"
#include "extended.hpp"
#include "roots.hpp"
#include "single/common.hpp"

#include <array>

namespace radix::elementary::detail {

using backend::Op;
using Ops = backend::math::Fused;

namespace {

// Fold the value and derivative into the Taylor coefficients once. The
// two independent chains for sinh(r) and cosh(r) then reduce to one
// packed polynomial evaluated at the exact displacement from n/32.
struct HyperbolicCell {
    math::Split<double> value, slope;
    backend::tables::SeriesTail tail;
};

template <Op K>
alignas(64) constexpr auto hyperbolic_cells = [] {
    std::array<HyperbolicCell, 257> cells{};
    for (unsigned i = 0; i < cells.size(); ++i) {
        const auto* t = backend::tables::sinh_cosh_grid + 4 * i;
        const double f = t[K == Op::cosh], g = t[K == Op::sinh];
        cells[i] = {{f, t[2 + (K == Op::cosh)]},
                    {g, t[2 + (K == Op::sinh)]},
                    {f / 2, g / 6, f / 24, g / 120, f / 720, g / 5040, f / 40320, g / 362880}};
    }
    return cells;
}();

inline constexpr double native_hyperbolic_guard = 0x1p-61;
inline constexpr double native_inverse_guard = 0x1p-62;
inline constexpr double native_tanh_guard = 0x1.8p-60;
inline constexpr double narrow_inverse_guard = 0x1p-47;

template <Op K, Real T, class Cell>
RADIX_KERNEL_INLINE T evaluate_cell(double t, const Cell& cell, bool first = false) noexcept {
    const double z = t * t;
    const double tail = Ops::polynomial8(t, z, cell.tail);
    if constexpr (std::same_as<T, float>) {
        const double head = Ops::madd(t, cell.slope.hi, cell.value.hi);
        const double v = Ops::madd(z, tail, head);
        // All accepted results are normal. Convert the relative bound
        // to a conservative distance in units of the binary64 spacing.
        constexpr auto guard = math::inverse_hyperbolic<K> ? narrow_inverse_guard : short_hyperbolic_guard;
        return single::checked_normal(v, static_cast<unsigned>(guard * 0x1p54), [] { return 0.f; });
    } else {
        const auto head = Ops::linear(cell.value, cell.slope, t);
        // At the left edge of the first nonzero sinh cell the leading
        // subtraction in linear() can fail to be exact.
        if constexpr (K == Op::sinh)
            if (first && 2 * head.hi < cell.value.hi) return 0.;
        const double rest = Ops::madd(z, tail, head.lo);
        constexpr double guard = K == Op::tanh                 ? native_tanh_guard
                                 : math::inverse_hyperbolic<K> ? native_inverse_guard
                                                               : native_hyperbolic_guard;
        const double margin = head.hi * guard;
        const double lower = head.hi + (rest - margin);
        const double upper = head.hi + (rest + margin);
        return lower == upper ? lower : 0.;
    }
}

template <Op K, Real T> RADIX_KERNEL_INLINE T series_hyperbolic(double x) noexcept {
    if constexpr (!math::inverse_hyperbolic<K>) {
        constexpr double bias = math::rounding_bias * (1. / 32);
        const double code = x + bias;
        const auto i = std::bit_cast<std::uint64_t>(code) & 511;
        const double t = x - (code - bias);
        if constexpr (K == Op::tanh)
            return evaluate_cell<K, T>(t, backend::tables::tanh_cells[i]);
        else
            return evaluate_cell<K, T>(t, hyperbolic_cells<K>[i], i == 1);
    } else {
        const backend::tables::SeriesCell* cell;
        if constexpr (K == Op::asinh) {
            const auto i = (std::bit_cast<std::uint64_t>(1. + x) >> 46) - (1023u << 6);
            if (i >= std::size(backend::tables::asinh_cells)) return 0.;
            cell = backend::tables::asinh_cells + i;
        } else if constexpr (K == Op::acosh) {
            const auto i = (std::bit_cast<std::uint64_t>(x - 1.) >> 46) - (1019u << 6);
            if (i >= std::size(backend::tables::acosh_cells)) return 0.;
            cell = backend::tables::acosh_cells + i;
        } else {
            const auto i = (0x3ff0000000000000ULL - std::bit_cast<std::uint64_t>(1. - x)) >> 46;
            if (i >= std::size(backend::tables::atanh_cells)) return 0.;
            cell = backend::tables::atanh_cells + i;
        }
        return evaluate_cell<K, T>(x - cell->center, *cell);
    }
}
} // namespace

template <Op K, Real T> T native_hyperbolic(T input) noexcept {
    const double x = std::abs(static_cast<double>(input));
    const bool valid = K == Op::acosh   ? input > 1 && input < constants::infinity<T>
                       : K == Op::atanh ? x > 0x1p-28 && x < 1.
                       : K == Op::asinh ? x > 0x1p-28 && x < constants::infinity<T>
                                        : x > 0x1p-28 && x <= 8.;
    if (valid) {
        const T v = series_hyperbolic<K, T>(x);
        if (v > 0) {
            if constexpr (K == Op::cosh || K == Op::acosh)
                return v;
            else if constexpr (std::same_as<T, float>) {
                const auto sign = std::bit_cast<std::uint32_t>(input) & 0x80000000u;
                return std::bit_cast<float>(std::bit_cast<std::uint32_t>(v) | sign);
            } else
                return Ops::signed_magnitude(v, input);
        }
    }
    return portable_hyperbolic<K>(input);
}

template float native_hyperbolic<Op::sinh, float>(float) noexcept;
template float native_hyperbolic<Op::cosh, float>(float) noexcept;
template float native_hyperbolic<Op::tanh, float>(float) noexcept;
template float native_hyperbolic<Op::asinh, float>(float) noexcept;
template float native_hyperbolic<Op::acosh, float>(float) noexcept;
template float native_hyperbolic<Op::atanh, float>(float) noexcept;
template double native_hyperbolic<Op::sinh, double>(double) noexcept;
template double native_hyperbolic<Op::cosh, double>(double) noexcept;
template double native_hyperbolic<Op::tanh, double>(double) noexcept;
template double native_hyperbolic<Op::asinh, double>(double) noexcept;
template double native_hyperbolic<Op::acosh, double>(double) noexcept;
template double native_hyperbolic<Op::atanh, double>(double) noexcept;

// Binary32 normal inputs have e = exponent_bits - 127. Adding two
// leaves a nonnegative remainder for the table index and an exact
// quotient shift of 43. Evaluate the same six terms as cube_seed.
namespace {
struct CubeCell {
    std::array<double, 6> coeff;
    double base;
};

alignas(64) constexpr auto cubes = [] {
    std::array<CubeCell, 48> result{};
    const auto& c = backend::tables::cube_series;
    for (unsigned i = 0; i < result.size(); ++i) {
        auto& cell = result[i];
        cell.base = backend::tables::cube_base[i];
        // Evaluate in integer mantissa offsets. Fold the change of
        // variable into each coefficient and square the offset exactly.
        const auto scale = backend::tables::cube_inverse[i % 16] * 0x1p-23;
        double factor = cell.base;
        for (unsigned j = 0; j < cell.coeff.size(); ++j) {
            factor *= scale;
            cell.coeff[j] = factor * c[j];
        }
    }
    return result;
}();

// Index by the sign and biased exponent. Pack the signed exponent
// adjustment above bit 22 and the 16-cell table offset below it.
constexpr auto cube_exponents = [] {
    std::array<std::uint32_t, 512> result{};
    for (unsigned i = 0; i < result.size(); ++i) {
        const auto e = (i & 255u) + 2;
        const auto scale = (e / 3 - 43u + (i & 256u)) << 23;
        result[i] = scale | (e % 3 << 4);
    }
    return result;
}();
} // namespace

template <> float native_cbrt(float x) noexcept {
    constexpr auto guard = backend::math::cube_seed_guard;
    const auto word = std::bit_cast<std::uint32_t>(x);
    if ((word & 0x7fffffffu) - 0x00800000u >= 0x7f000000u) return portable_cbrt(x);
    const auto code = cube_exponents[word >> 23];
    const auto fraction = word & 0x7fffffu;
    const auto& cell = cubes[(code & 0x30u) + (fraction >> 19)];
    const auto d = static_cast<int>(fraction & 0x7ffff) - 0x40000;
    const double t = d, z = t * t;
    const auto& coeff = cell.coeff;
    const double a = Ops::madd(t, coeff[1], coeff[0]);
    const double b = Ops::madd(t, coeff[3], coeff[2]);
    const double c = Ops::madd(t, coeff[5], coeff[4]);
    const double p = Ops::madd(z, Ops::madd(z, c, b), a);
    const double v = Ops::madd(t, p, cell.base);
    // The normalized root is in [1,2). Include the smaller binary64
    // spacing just below one when testing the distance to a midpoint.
    constexpr auto margin = static_cast<unsigned>(guard * 0x1p53);
    const float root = single::checked_normal(v, margin, [&] {
        const auto exponent = 127u + ((code >> 4) & 3u);
        const auto m = std::bit_cast<float>(fraction | (exponent << 23));
        return cube_midpoint<Ops>(m, static_cast<float>(v - guard), static_cast<float>(v + guard));
    });
    return std::bit_cast<float>(std::bit_cast<std::uint32_t>(root) + (code & 0xff800000u));
}

template <> double native_cbrt(double x) noexcept {
    return cube_root<double, Ops>(x);
}

} // namespace radix::elementary::detail
