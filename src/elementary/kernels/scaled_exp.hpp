#pragma once

#include "fused_power.hpp"
#include "elementary/tables/scalar_tables.hpp"
#include <array>
#include <bit>

namespace radix::backend::grid {

// Interleaved biased heads and relative errors. Keep both the scalar
// and AVX2 loads within one array of doubles. A head is a bit
// pattern until the full exponent increment has been added.
alignas(64) inline constexpr auto exp_words =
    std::bit_cast<std::array<double, 2048>>(scalar::powers);

inline constexpr double scaled_exp_guard = 0x1p-63;
inline constexpr unsigned exp_shift = 42;
inline constexpr unsigned exp_index_mask = 2 * 1023;
inline constexpr double exp_steps = 1024 * exp_constants::inv_ln2;

// For nonzero n the FMA remainder is exact on a 2^-64 grid. Form
// n*(1+a) while the table loads are in flight. The guard covers the
// omitted a*relative term and the degree-four approximation.
template<class Ops, class V>
RADIX_KERNEL_INLINE Endpoints<V> scaled_exp(V x, V encoded, V h, V relative) noexcept {
    const V n = encoded - math::rounding_bias;
    const V a = Ops::madd(n, V{-scalar::step}, x);
    const V e = Ops::madd(Ops::madd(n, a, n), V{-scalar::step_low}, relative);
    const V z = a*a;
    const V p = Ops::madd(a, V{scalar::cubic}, V{.5});
    const V small = Ops::madd(z, Ops::madd(z, V{1./24}, p), e);
    return {Ops::madd(h, (a - scaled_exp_guard) + small, h),
            Ops::madd(h, (a + scaled_exp_guard) + small, h)};
}

}  // namespace radix::backend::grid
