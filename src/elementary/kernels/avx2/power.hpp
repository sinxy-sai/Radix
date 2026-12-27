#pragma once

#include "table.hpp"
#include "../exp_kernel.hpp"
#include "../scaled_exp.hpp"
#include "../log_kernel.hpp"
#include "../rounding.hpp"

namespace radix::backend::avx2 {

template<Op Kernel, class Ops>
RADIX_KERNEL_INLINE unsigned grid_log(D4 x, D4& result, const double* input) noexcept {
    const D4 d = x - 1.;
    if (all(_mm256_cmp_pd(magnitude(d), _mm256_set1_pd(grid::direct_limit), _CMP_LE_OQ))) {
        const auto bounds = grid::direct<Kernel, Ops>(d);
        result = bounds.lower;
        return uncertain(bounds);
    }

    // Translate [min_normal, infinity) to the bottom of the signed
    // 64-bit range. The index uses just the fraction, and even invalid
    // lanes give bounded k and r. Only their results need replacing.
    const auto bits = _mm256_castpd_si256(x.v);
    const auto shifted = _mm256_add_epi64(bits, _mm256_set1_epi64x(0x7ff0000000000000LL));
    const auto valid = _mm256_cmpgt_epi64(_mm256_set1_epi64x(-0x0020000000000000LL), shifted);
    const auto l = log_positive<Ops, false>(x, input);
    const auto bounds = grid::finish_log<Kernel, Ops>(l, D4{magnitude(l.value.hi)});
    result = bounds.lower;
    const auto equal = _mm256_cmp_pd(bounds.lower.v, bounds.upper.v, _CMP_EQ_OQ);
    return _mm256_movemask_pd(_mm256_and_pd(_mm256_castsi256_pd(valid), equal)) ^ 15;
}

// Common broadcast exponents can skip both table lookups. The caller
// has already restricted x to finite, positive, normal values.
inline bool simple_power(D4 x, D4 y, D4& result) noexcept {
    if (!all(_mm256_cmp_pd(y.v, _mm256_permute4x64_pd(y.v, 0), _CMP_EQ_OQ))) return false;
    const double e = _mm_cvtsd_f64(_mm256_castpd256_pd128(y.v));
    if (e == 2.) result = x*x;
    else if (e == .5) result = _mm256_sqrt_pd(x.v);
    else if (e == -1.) result = 1./x;
    else if (e == 1.) result = x;
    else if (e == 0.) result = 1.;
    else return false;
    return true;
}

// The same scaled reconstruction as scalar exp. The caller masks
// exceptional inputs to zero before computing the cell offsets.
template<class Ops>
RADIX_KERNEL_INLINE unsigned scaled_exp(D4 x, D4& result) noexcept {
    const D4 encoded = Ops::madd(x, D4{grid::exp_steps}, D4{math::rounding_bias});
    const auto bits = _mm256_castpd_si256(encoded.v);
    const auto i = _mm256_and_si256(_mm256_slli_epi64(bits, 1), _mm256_set1_epi64x(grid::exp_index_mask));
    const auto cell = load_pairs(grid::exp_words.data(), i);
    const auto biased = _mm256_castpd_si256(cell.head.v);
    const auto shift = _mm256_slli_epi64(bits, grid::exp_shift);
    const D4 h = _mm256_castsi256_pd(_mm256_add_epi64(biased, shift));
    const auto bounds = grid::scaled_exp<Ops>(x, encoded, h, cell.tail);
    result = bounds.lower;
    return uncertain(bounds);
}

template<Op Kernel, class Ops>
RADIX_KERNEL_INLINE unsigned grid_exp(D4 x, D4 tail, D4 weight, D4& result) noexcept {
    constexpr bool two = Kernel == Op::exp2, minus = Kernel == Op::expm1;
    const ExpStep<grid::exp_bits> step(x * (two ? 512. : grid::steps));
    const auto r = grid::reduce<Kernel, Ops>(x, step.n, tail);
    const auto cell = load_pairs(grid::power_words.data(), _mm256_slli_epi64(step.i, 1));
    const auto v = grid::reconstruct<Kernel, Ops>(r, cell.head, cell.tail, minus ? step.inverse() : D4{0.});
    const auto bounds = grid::finish_exp<Kernel, Ops>(v, weight);
    result = step.scale(bounds.lower);
    return uncertain(bounds);
}

template<Op Kernel, class Ops>
RADIX_KERNEL_INLINE unsigned grid_prefix(D4 x, D4 y, D4& result) noexcept {
    if constexpr (Kernel == Op::log1p || Kernel == Op::expm1) {
        if (all(_mm256_cmp_pd(magnitude(x), _mm256_set1_pd(grid::direct_limit), _CMP_LE_OQ))) {
            const auto bounds = grid::direct<Kernel, Ops>(x);
            const auto tiny = _mm256_cmp_pd(magnitude(x), _mm256_set1_pd(0x1p-55), _CMP_LT_OQ);
            result = select(tiny, x, bounds.lower);
            return uncertain(bounds);
        }
    }
    if constexpr (Kernel == Op::exp || Kernel == Op::exp2 || Kernel == Op::expm1) {
        __m256d valid;
        if constexpr (Kernel == Op::expm1) {
            // In mixed groups the unscaled endpoint test also covers
            // cancellation. Tiny values that lose sign or bits retry.
            valid = _mm256_and_pd(_mm256_cmp_pd(x.v, _mm256_set1_pd(-18.), _CMP_GT_OQ),
                                  _mm256_cmp_pd(x.v, _mm256_set1_pd(700.), _CMP_LE_OQ));
        } else {
            constexpr double limit = Kernel == Op::exp2 ? 1022. : 700.;
            valid = _mm256_cmp_pd(magnitude(x), _mm256_set1_pd(limit), _CMP_LE_OQ);
        }
        const unsigned retry = _mm256_movemask_pd(valid) ^ 15;
        const D4 safe = _mm256_and_pd(valid, x.v);
        if constexpr (Kernel == Op::exp)
            return retry | scaled_exp<Ops>(safe, result);
        else
            return retry | grid_exp<Kernel, Ops>(safe, 0., 1., result);
    } else {
        static_assert(Kernel == Op::pow || Kernel == Op::log1p);
        math::Split<D4> u{x, 0.};
        if constexpr (Kernel == Op::log1p) u = math::sum(D4{1.}, x);
        const auto valid = _mm256_and_pd(_mm256_cmp_pd(u.hi.v, _mm256_set1_pd(0x1p-1022), _CMP_GE_OQ),
            _mm256_cmp_pd(u.hi.v, _mm256_set1_pd(constants::infinity<double>), _CMP_LT_OQ));
        if (!all(valid)) return 15;
        if constexpr (Kernel == Op::pow) {
            if (simple_power(x, y, result)) return 0;
            if (!all(_mm256_cmp_pd(magnitude(y), _mm256_set1_pd(1024.), _CMP_LE_OQ))) return 15;
        }
        auto l = log_positive<Ops, Kernel == Op::pow>(u.hi);
        if constexpr (Kernel == Op::pow) {
            const auto t = math::log_times<Ops>(l.value, y);
            if (!all(_mm256_cmp_pd(magnitude(t.hi), _mm256_set1_pd(700.), _CMP_LT_OQ))) return 15;
            const D4 weight = Ops::madd(l.square, D4{magnitude(y)}, D4{grid::pow_floor});
            return grid_exp<Kernel, Ops>(t.hi, t.lo, weight, result);
        } else {
            // For tiny log1p the omitted square of the correction can
            // exceed the relative floor.
            const auto tiny = _mm256_cmp_pd(magnitude(x), _mm256_set1_pd(0x1p-11), _CMP_LE_OQ);
            const unsigned retry = _mm256_movemask_pd(tiny);
            l.value.lo = l.value.lo + u.lo/u.hi;
            const auto bounds = grid::finish_log<Kernel, Ops>(l, D4{magnitude(l.value.hi)});
            result = bounds.lower;
            return retry | uncertain(bounds);
        }
    }
}

// A doubtful lane sends its group through the same scalar refinement
// as the tail. Zero and tiny lanes with an exact shortcut are safe.
inline bool inside(const math::Split<D4>& v, D4 limit) noexcept {
    const auto previous = _mm256_sub_epi64(_mm256_castpd_si256(magnitude(v.hi)), _mm256_set1_epi64x(1));
    const D4 unit = _mm256_castsi256_pd(_mm256_and_si256(previous, _mm256_set1_epi64x(0x7ff0000000000000LL)));
    return all(_mm256_cmp_pd(magnitude(v.lo), (limit*unit).v, _CMP_LT_OQ));
}

inline D4 log_margin(const D4& l) noexcept {
    const auto far = _mm256_cmp_pd(magnitude(l), _mm256_set1_pd(.125), _CMP_GE_OQ);
    return select(far, math::far_log_limit, math::log_limit);
}

template<Op Kernel, class Ops>
RADIX_KERNEL_INLINE bool logarithmic(const D4& x, const D4& y, D4& result) noexcept {
    math::Split<D4> u{x, 0.0};
    __m256d small{};
    D4 direct = 0.;
    if constexpr (Kernel == Op::log1p) {
        small = _mm256_cmp_pd(magnitude(x), _mm256_set1_pd(0x1p-8), _CMP_LE_OQ);
        if (_mm256_movemask_pd(small)) {
            // Mixed groups stay vectorized. Mask the other lanes before
            // evaluating the polynomial so even a huge input is safe.
            const D4 t = _mm256_and_pd(small, x.v);
            const auto l = math::log_reduced<Ops, true>(t, D4{0.}, D4{0.});
            if (!inside(l, math::log_limit)) return false;
            const auto tiny = _mm256_cmp_pd(magnitude(x), _mm256_set1_pd(0x1p-54), _CMP_LT_OQ);
            direct = select(tiny, x, l.hi);
            if (all(small)) { result = direct; return true; }
        }
        u = math::sum(D4{1.0}, x);
    }
    const auto valid = _mm256_and_pd(_mm256_cmp_pd(u.hi.v, _mm256_set1_pd(0x1p-1022), _CMP_GE_OQ),
                                     _mm256_cmp_pd(u.hi.v, _mm256_set1_pd(constants::infinity<double>), _CMP_LT_OQ));
    if (!all(valid)) return false;
    if constexpr (Kernel == Op::pow)
        if (simple_power(x, y, result)) return true;
    const auto l = log_positive<Ops, Kernel == Op::pow>(u.hi);
    if constexpr (Kernel == Op::log || Kernel == Op::log2 || Kernel == Op::log10) {
        const auto v = math::log_result<Kernel, Ops>(l);
        if (!inside(v, log_margin(l.hi))) return false;
        result = v.hi;
    }
    if constexpr (Kernel == Op::log1p) {
        const auto v = math::fast_sum(l.hi, l.lo + u.lo / u.hi);
        if (!inside(v, log_margin(v.hi))) return false;
        result = select(small, direct, v.hi);
    }
    if constexpr (Kernel == Op::pow) {
        // Mixed groups with special exponents and the overflow/gradual
        // underflow boundaries use the scalar rules.
        if (!all(_mm256_cmp_pd(magnitude(y), _mm256_set1_pd(0x1p64), _CMP_LT_OQ))) return false;
        const auto simple = _mm256_or_pd(
            _mm256_cmp_pd(magnitude(y), _mm256_set1_pd(1.), _CMP_EQ_OQ),
            _mm256_or_pd(_mm256_cmp_pd(y.v, _mm256_set1_pd(0.5), _CMP_EQ_OQ),
                         _mm256_cmp_pd(y.v, _mm256_set1_pd(2.), _CMP_EQ_OQ)));
        if (_mm256_movemask_pd(simple)) return false;
        const auto p = math::log_times<Ops>(l, y);
        if (!all(_mm256_cmp_pd(magnitude(p.hi), _mm256_set1_pd(700.), _CMP_LE_OQ))) return false;
        const ExpStep step(p.hi * (32 * exp_constants::inv_ln2));
        const auto m = math::pow_kernel<Ops>(p, step.n,
            gather(tables::exp_hi, step.i), gather(tables::exp_lo, step.i));
        const auto large = _mm256_cmp_pd(magnitude(p.hi), _mm256_set1_pd(8.), _CMP_GT_OQ);
        if (!inside(m, select(large, math::large_power_limit, math::power_limit))) return false;
        result = step.scale(m.hi);
    }
    return true;
}

template<Op Kernel, class Ops>
RADIX_KERNEL_INLINE bool exponential(const D4& x, D4& result) noexcept {
    constexpr bool two = Kernel == Op::exp2, minus_one = Kernel == Op::expm1;
    if (!all(_mm256_cmp_pd(magnitude(x), _mm256_set1_pd(two ? 1022. : 700.), _CMP_LE_OQ)))
        return false;
    if constexpr (minus_one)
        if (!all(_mm256_cmp_pd(x.v, _mm256_set1_pd(-38.), _CMP_GT_OQ))) return false;
    const ExpStep step(x * (two ? 32. : 32 * exp_constants::inv_ln2));
    const auto m = math::exp_kernel<Kernel, Ops>(x, step.n,
        gather(tables::exp_hi, step.i), gather(tables::exp_lo, step.i), minus_one ? step.inverse() : D4{0.});
    if (!inside(m, minus_one ? math::expm1_limit : math::exp_limit)) return false;
    result = step.scale(m.hi);
    if constexpr (minus_one)
        result = select(_mm256_cmp_pd(magnitude(x), _mm256_set1_pd(0x1p-55), _CMP_LT_OQ), x, result);
    return true;
}

}  // namespace radix::backend::avx2
