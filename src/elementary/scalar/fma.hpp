#pragma once

#include "elementary/kernels/scaled_exp.hpp"
#include <array>
#include <bit>
#include <cstdint>

namespace radix::elementary::detail {

namespace scalar = backend::scalar;

inline constexpr double scalar_log_guard = 0x1p-64;
inline constexpr double binary_log_guard = 0x1p-63;
inline constexpr double scalar_exp2_guard = 0x1p-62;

// Both constructions have finite, ordered endpoints. One ordered comparison
// tests equality, including at powers of two with unequal adjacent spacings.
RADIX_KERNEL_INLINE bool same_rounding(backend::grid::Endpoints<double> bounds) noexcept {
    return bounds.lower >= bounds.upper;
}

// Bring the scale into the final FMA. The low ten bits of encoded
// cancel the bias already subtracted from the head in the table.
struct ScaledHead { double value, relative; };

RADIX_KERNEL_INLINE ScaledHead scaled_head(double encoded) noexcept {
    namespace grid = backend::grid;
    const auto bits = std::bit_cast<std::uint64_t>(encoded);
    const auto i = (bits << 1) & grid::exp_index_mask;
    const auto biased = std::bit_cast<std::uint64_t>(grid::exp_words[i]);
    const double h = std::bit_cast<double>(biased + (bits << grid::exp_shift));
    return {h, grid::exp_words[i + 1]};
}

template<class Ops>
RADIX_KERNEL_INLINE backend::grid::Endpoints<double> scalar_exp(double x) noexcept {
    namespace grid = backend::grid;
    const double encoded = Ops::madd(x, grid::exp_steps, backend::math::rounding_bias);
    const auto [h, relative] = scaled_head(encoded);
    return grid::scaled_exp<Ops>(x, encoded, h, relative);
}

// Evaluate the polynomial directly in the exact dyadic remainder.
// Folding powers of ln(2) into the coefficients removes a dependency
// on the leading multiplication.
inline constexpr double exp2_terms[] {
    0x1.ebfbdff82c58fp-3, 0x1.c6b08d704a0c0p-5, 0x1.3b2ab6fba4e77p-7
};
template<class Ops>
RADIX_KERNEL_INLINE backend::grid::Endpoints<double> scalar_exp2(double x) noexcept {
    constexpr double guard = scalar_exp2_guard;
    // Here ulp(bias) is 1/1024. The exponent bits vanish on shifting
    // left by 42, so the same table forms the scaled high word.
    constexpr double bias = backend::math::rounding_bias * 0x1p-10;
    const double encoded = x + bias;
    const auto [h, relative] = scaled_head(encoded);
    const double t = x - (encoded - bias);
    const double a = t * (1024 * scalar::step);
    const double z = t * t;
    const double p = Ops::madd(z, exp2_terms[2], Ops::madd(t, exp2_terms[1], exp2_terms[0]));
    const double small = Ops::madd(z, p, relative);
    return {Ops::madd(h, (a - guard) + small, h),
            Ops::madd(h, (a + guard) + small, h)};
}

// Carry both words of y*log(x). The unnormalized tail can be large
// compared with the displacement, so use it in every nonlinear term.
inline constexpr double scalar_pow_floor = 0x1p-62;
inline constexpr double scalar_pow_guard = 0x1p-48;

template<class Ops>
RADIX_KERNEL_INLINE backend::grid::Endpoints<double>
scalar_power(backend::math::Split<double> product, double weight) noexcept {
    namespace grid = backend::grid;
    const double encoded = Ops::madd(product.hi, grid::exp_steps, backend::math::rounding_bias);
    const double n = encoded - backend::math::rounding_bias;
    const auto [h, relative] = scaled_head(encoded);
    const double a = Ops::madd(-n, scalar::step, product.hi);
    const double e = Ops::madd(-n, scalar::step_low, product.lo);
    const double d = a + e;
    const double z = d * d;
    const double p = Ops::madd(d, 1./6, .5);
    const double q = Ops::madd(d, 1./120, 1./24);
    const double small = Ops::madd(z, Ops::madd(z, q, p), e + relative);
    const double guard = Ops::madd(weight, scalar_pow_guard, scalar_pow_floor);
    return {Ops::madd(h, (a - guard) + small, h),
            Ops::madd(h, (a + guard) + small, h)};
}

// Clear twelve low bits of the biased head. In the expm1 fast range
// the scaled head is a multiple of 2^-53 and is below 2^47, so h-1
// is exact even for h < 1/2. Move the removed bits into the correction.
inline constexpr double scalar_expm1_guard = 0x1p-62;
alignas(64) inline constexpr auto minus_one_cells = [] {
    std::array<scalar::Power, 1024> out{};
    for (std::uint64_t i = 0; i < 1024; ++i) {
        const auto cell = scalar::powers[i];
        const auto bits = cell.biased + (i << 42);
        const double full = std::bit_cast<double>(bits);
        const double head = std::bit_cast<double>(bits & ~0xfffULL);
        out[i] = {cell.biased & ~0xfffULL, ((full - head) + full * cell.relative) / head};
    }
    return out;
}();

template<class Ops>
RADIX_KERNEL_INLINE backend::grid::Endpoints<double> scalar_expm1(double x) noexcept {
    const double code = Ops::madd(x, backend::grid::exp_steps, backend::math::rounding_bias);
    const double n = code - backend::math::rounding_bias;
    const auto bits = std::bit_cast<std::uint64_t>(code);
    const auto& cell = minus_one_cells[bits & 1023];
    const double h = std::bit_cast<double>(cell.biased + (bits << 42));
    const double t = Ops::madd(-n, scalar::step, x);
    const double z = t * t;
    const double c = Ops::madd(-n, scalar::step_low, cell.relative);
    const double p = Ops::madd(z, 1./24, Ops::madd(t, scalar::cubic, .5));
    const double small = Ops::madd(z, p, Ops::madd(t, c, c));
    return {Ops::madd(h, (t - scalar_expm1_guard) + small, h - 1.),
            Ops::madd(h, (t + scalar_expm1_guard) + small, h - 1.)};
}

// Interleave the existing high and low words at compile time. A cell
// then fits in one aligned load and both k-dependent sums use one FMA.
struct alignas(16) LogTable { double pair[1024][2]; };
template<backend::Op Kernel>
inline constexpr LogTable log_table = [] {
    constexpr bool ten = Kernel == backend::Op::log10, two = Kernel == backend::Op::log2;
    LogTable t{};
    for (unsigned i = 0; i < 1024; ++i) {
        t.pair[i][0] = two ? scalar::binary[i] : ten ? scalar::decimal[i] : scalar::natural[i];
        t.pair[i][1] = two ? scalar::binary_low[i] : ten ? scalar::decimal_low[i] : backend::grid::tails[i];
    }
    return t;
}();

// Scalar grids keep j/1024 and the split logarithm in separate
// tables. The AVX2 gather grid packs exactly these same values together.
struct LogParts {
    double displacement, base, extra;
};

template<backend::Op Kernel, class Ops>
RADIX_KERNEL_INLINE LogParts log_parts(double x, unsigned top) noexcept {
    const int k = static_cast<int>(top >> 10) - 1023;
    const auto i = top & 1023;
    // r lies on a 2^-62 grid. Cell 1023 has inverse 1/2 in all three bases.
    const double r = Ops::madd(Ops::significand(x), scalar::inverse[i], -1.);
    const auto [base, extra] = Ops::log_parts(k, log_table<Kernel>.pair[1023], log_table<Kernel>.pair[i]);
    return {r, base, extra};
}

// The log table and the polynomial use the requested base throughout.
// The leading sum and its residual overlap evaluation of the nonlinear part.
template<backend::Op Kernel, class Ops>
RADIX_KERNEL_INLINE backend::grid::Endpoints<double> scalar_log(double x, unsigned top) noexcept {
    constexpr bool ten = Kernel == backend::Op::log10, two = Kernel == backend::Op::log2;
    constexpr double scale = two ? scalar::binary_scale : scalar::scale;
    constexpr double guard = two ? binary_log_guard : scalar_log_guard;
    constexpr auto c = two ? scalar::binary_terms : ten ? scalar::decimal_terms : scalar::natural_terms;
    const auto [r, base, extra] = log_parts<Kernel, Ops>(x, top);
    const auto a = ten || two ? backend::math::add_product<Ops>(base, r, scale)
                              : backend::math::fast_sum(base, r);
    const double z = r*r;
    const double tail = Ops::madd(z, Ops::cubic(r, z, c), extra);
    return {a.hi + ((a.lo - guard) + tail),
            a.hi + ((a.lo + guard) + tail)};
}

}  // namespace radix::elementary::detail
