#pragma once

#include "kernels/scaled_exp.hpp"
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
template<class Ops>
RADIX_KERNEL_INLINE backend::grid::Endpoints<double> scalar_exp(double x) noexcept {
    namespace grid = backend::grid;
    const double encoded = Ops::madd(x, grid::exp_steps, backend::math::rounding_bias);
    const auto bits = std::bit_cast<std::uint64_t>(encoded);
    const auto i = (bits << 1) & grid::exp_index_mask;
    const auto biased = std::bit_cast<std::uint64_t>(grid::exp_words[i]);
    const double h = std::bit_cast<double>(biased + (bits << grid::exp_shift));
    return grid::scaled_exp<Ops>(x, encoded, h, grid::exp_words[i+1]);
}

// For exp2 the 1/1024 reduction is exact. Here |a| <= ln(2)/2048.
// Allow 2^-62 for replacing ln(2) by its high word, the rounded
// product, the omitted a*relative term, and degree-four truncation.
template<class Ops>
RADIX_KERNEL_INLINE backend::grid::Endpoints<double> scalar_exp2(double x) noexcept {
    namespace grid = backend::grid;
    constexpr double guard = scalar_exp2_guard;
    const double encoded = Ops::madd(x, 1024., backend::math::rounding_bias);
    const auto bits = std::bit_cast<std::uint64_t>(encoded);
    const auto i = (bits << 1) & grid::exp_index_mask;
    const auto biased = std::bit_cast<std::uint64_t>(grid::exp_words[i]);
    const double h = std::bit_cast<double>(biased + (bits << grid::exp_shift));
    const double n = encoded - backend::math::rounding_bias;
    const double a = (x - n * 0x1p-10) * (1024 * scalar::step);
    const double z = a * a;
    const double p = Ops::madd(z, 1./24, Ops::madd(a, 1./6, .5));
    const double small = Ops::madd(z, p, grid::exp_words[i + 1]);
    return {Ops::madd(h, (a - guard) + small, h),
            Ops::madd(h, (a + guard) + small, h)};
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

// The log table and the polynomial use the requested base throughout.
// The leading sum and its residual overlap evaluation of the nonlinear part.
template<backend::Op Kernel, class Ops>
RADIX_KERNEL_INLINE backend::grid::Endpoints<double> scalar_log(double x, unsigned top) noexcept {
    constexpr bool ten = Kernel == backend::Op::log10, two = Kernel == backend::Op::log2;
    constexpr double scale = two ? scalar::binary_scale : scalar::scale;
    constexpr double guard = two ? binary_log_guard : scalar_log_guard;
    constexpr auto c = two ? scalar::binary_terms : ten ? scalar::decimal_terms : scalar::natural_terms;
    const int k = static_cast<int>(top >> 10) - 1023;
    const auto i = top & 1023;
    // r lies on a 2^-62 grid. Cell 1023 has inverse 1/2 in all three bases.
    const double r = Ops::madd(Ops::significand(x), scalar::inverse[i], -1.);
    const auto [base, extra] = Ops::log_parts(k, log_table<Kernel>.pair[1023], log_table<Kernel>.pair[i]);
    const auto a = ten || two ? backend::math::add_product<Ops>(base, r, scale)
                              : backend::math::fast_sum(base, r);
    const double z = r*r;
    const double tail = Ops::madd(z, Ops::cubic(r, z, c), extra);
    return {a.hi + ((a.lo - guard) + tail),
            a.hi + ((a.lo + guard) + tail)};
}

}  // namespace radix::elementary::detail
