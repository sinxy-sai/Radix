#pragma once

#include "table.hpp"
#include "../log_kernel.hpp"
#include "../rounding.hpp"
#include "../trig_kernel.hpp"
#include "core/backend/tables/atan_grid.hpp"

namespace radix::backend::avx2 {

// Refine only the lanes failing the existing midpoint test.
template<class Ops>
RADIX_KERNEL_INLINE unsigned unstable(const math::Split<D4>& value, const D4& reduced, double guard) noexcept {
    const auto previous = _mm256_sub_epi64(_mm256_castpd_si256(magnitude(value.hi)), _mm256_set1_epi64x(1));
    const D4 unit = _mm256_castsi256_pd(_mm256_and_si256(previous, _mm256_set1_epi64x(0x7ff0000000000000LL)));
    const auto limit = math::midpoint_limit<Ops>(unit, reduced, guard);
    return _mm256_movemask_pd(_mm256_cmp_pd(magnitude(value.lo), limit.v, _CMP_NLT_UQ));
}

// sin and cos need only one of the two series in each lane. Choose
// its leading pair and coefficients before the compensated products.
template<class Ops>
RADIX_KERNEL_INLINE math::Split<D4> circular_value(const math::Split<D4>& r,
                                                  const math::Split<D4>& z, __m256d swap) noexcept {
    const auto& s = math::circular_coefficients[0];
    const auto& c = math::circular_coefficients[1];
    const math::Split<D4> lead{select(swap, 1., r.hi), select(swap, 0., r.lo)};
    const auto pair = [&](int i) {
        return Ops::madd(z.hi, select(swap, c.tail[i+1], s.tail[i+1]), select(swap, c.tail[i], s.tail[i]));
    };
    const D4 w = z.hi*z.hi;
    const D4 tail = Ops::madd(w, Ops::madd(w, pair(4), pair(2)), pair(0));
    return math::odd_series<Ops>(lead, z, select(swap, c.c3, s.c3), select(swap, c.c3lo, s.c3lo),
                                 select(swap, c.c5, s.c5), select(swap, c.c5lo, s.c5lo), tail);
}

struct CircleReduction {
    math::Split<D4> remainder;
    __m256i phase;
    unsigned retry;
};

// A large argument, a pole needing fixed-point reduction, or a NaN
// invalidates only its own lane. Keep all other lanes in the vector path.
RADIX_KERNEL_INLINE CircleReduction reduce_circle(D4 x) noexcept {
    const auto ax = magnitude(x);
    const auto valid = _mm256_cmp_pd(ax, _mm256_set1_pd(0x1p20), _CMP_LT_OQ);
    const D4 safe = _mm256_and_pd(ax, valid);
    const D4 encoded = safe * math::two_over_pi + math::rounding_bias;
    const auto r = math::subtract_quadrants(safe, encoded - math::rounding_bias);
    const auto ordinary = _mm256_or_pd(_mm256_cmp_pd(safe.v, _mm256_set1_pd(1.), _CMP_LE_OQ),
                                      _mm256_cmp_pd(magnitude(r.hi), _mm256_set1_pd(0x1p-27), _CMP_GE_OQ));
    const unsigned retry = 15u ^ _mm256_movemask_pd(_mm256_and_pd(valid, ordinary));
    return {r, _mm256_castpd_si256(encoded.v), retry};
}

template<class Ops>
RADIX_KERNEL_INLINE CircleReduction reduce_turn(D4 x) noexcept {
    const auto ax = magnitude(x);
    const auto valid = _mm256_cmp_pd(ax, D4{0x1p50}.v, _CMP_LT_OQ);
    const D4 twice = 2. * D4{_mm256_and_pd(ax, valid)};
    const D4 encoded = twice + math::rounding_bias;
    const D4 t = twice - (encoded - math::rounding_bias);
    const auto r = math::multiply<Ops>(math::Split<D4>{t, 0.}, {math::half_pi, math::half_pi_low});
    // The scalar entry supplies signed zeros at axes and handles very
    // small turns with a wider exponent range.
    const auto ordinary = _mm256_cmp_pd(magnitude(t), D4{0x1p-149}.v, _CMP_GE_OQ);
    return {r, _mm256_castpd_si256(encoded.v), 15u ^ unsigned(_mm256_movemask_pd(ordinary))};
}

template<Op Kernel, class Ops>
RADIX_KERNEL_INLINE unsigned circular(const D4& x, D4& result) noexcept {
    constexpr bool turns = Kernel == Op::sinpi || Kernel == Op::cospi;
    constexpr bool cosine = Kernel == Op::cos || Kernel == Op::cospi;
    const auto [r, quadrant, retry] = turns ? reduce_turn<Ops>(x) : reduce_circle(x);
    if (retry == 15) return 15;
    const auto z = math::raw_product<Ops>(r, r);
    const auto phase = _mm256_add_epi64(quadrant, _mm256_set1_epi64x(cosine));
    const auto swap = _mm256_castsi256_pd(_mm256_slli_epi64(phase, 63));
    auto sign = _mm256_castsi256_pd(_mm256_slli_epi64(phase, 62));
    math::Split<D4> value;
    if constexpr (Kernel == Op::tan) {
        const auto s = math::sine<Ops>(r, z), c = math::cosine<Ops>(z);
        value = {select(swap, c.hi, s.hi), select(swap, c.lo, s.lo)};
        const math::Split<D4> b{select(swap, s.hi, c.hi), select(swap, s.lo, c.lo)};
        value = math::quotient<Ops>(value, b);
        sign = swap;
    } else {
        value = circular_value<Ops>(r, z, swap);
    }
    result = value.hi;
    if constexpr (!cosine) sign = _mm256_xor_pd(sign, x.v);
    result = _mm256_xor_pd(result.v, _mm256_and_pd(sign, _mm256_set1_pd(-0.0)));
    return retry | unstable<Ops>(value, r.hi, math::circular_guard);
}

using Pair = math::Split<D4>;

inline Pair choose(__m256d mask, const Pair& yes, const Pair& no) noexcept {
    return {select(mask, yes.hi, no.hi), select(mask, yes.lo, no.lo)};
}

inline Pair negate(const Pair& t) noexcept { return {0. - t.hi, 0. - t.lo}; }

inline D4 copy_sign(const D4& value, const D4& x) noexcept {
    return _mm256_or_pd(magnitude(value), _mm256_and_pd(x.v, _mm256_set1_pd(-0.0)));
}

template<Op Kernel, class Ops>
RADIX_KERNEL_INLINE unsigned inverse(const D4& x, D4& result) noexcept {
    const D4 ax = magnitude(x);
    if (!all(_mm256_cmp_pd(ax.v, _mm256_set1_pd(1.), _CMP_LT_OQ))) return 15;
    const auto small = _mm256_cmp_pd(ax.v, _mm256_set1_pd(0.5), _CMP_LE_OQ);
    const D4 t = (1. - ax) * 0.5;
    // When |x| > 1/2, t is the exact square of the half-angle
    // argument. Start the polynomial before sqrt and its correction.
    const D4 square = ax*ax;
    const Pair z{select(small, square, t), select(small, Ops::residual(ax, ax, square), 0.)};
    const auto root = math::corrected_root<Ops>(t, D4{_mm256_sqrt_pd(t.v)});
    const auto r = choose(small, {ax, 0.}, root);
    const auto a = math::asin_small<Ops>(r, z);
    Pair v;
    if constexpr (Kernel == Op::acos) {
        const auto units = select(small, 1., select(x.v, 2., 0.));
        const auto scale = select(_mm256_xor_pd(small, x.v), -1., 1.) * select(small, 1., 2.);
        v = math::offset(units, Pair{scale * a.hi, scale * a.lo});
    } else {
        const auto scale = select(small, 1., -2.);
        v = math::offset(select(small, 0., 1.), Pair{scale * a.hi, scale * a.lo});
    }
    result = Kernel == Op::acos ? v.hi : copy_sign(v.hi, x);
    return unstable<Ops>(v, r.hi, math::asin_guard);
}

// acos(x) = b - y*P(z), P(z) = asin(sqrt(z))/sqrt(z).
// Split P before multiplying by the signed argument. Its polynomial and
// the corrected square root can run independently. See accuracy/bounds.py.
inline constexpr double acos_grid_guard = 0x1p-52;
inline constexpr double acos_grid_floor = 0x1p-16;

template<class Ops>
RADIX_KERNEL_INLINE unsigned fused_acos(D4 x, D4& result) noexcept {
    // Avoid an invalid square root or division while repairing only affected lanes.
    D4 a = magnitude(x);
    const auto valid = _mm256_cmp_pd(a.v, _mm256_set1_pd(1.), _CMP_LT_OQ);
    const unsigned invalid = _mm256_movemask_pd(valid) ^ 15;
    if (invalid) {
        x = _mm256_and_pd(valid, x.v);
        a = _mm256_and_pd(valid, a.v);
    }
    const auto small = _mm256_cmp_pd(a.v, _mm256_set1_pd(.5), _CMP_LE_OQ);
    const D4 t = (1. - a)*.5;
    const D4 s = _mm256_sqrt_pd(t.v);
    const D4 square = x*x;
    const D4 z = select(small, square, t);
    const D4 ze = select(small, Ops::residual(x, x, square), 0.);
    const D4 tail = math::polynomial<Ops>(tables::asin_tail, z);
    const auto c = math::add_product<Ops>(D4{1./6}, z, D4{3./40});
    const D4 e = (c.lo + 0x1.5555555555555p-57) + Ops::madd(z, D4{0x1.999999999999ap-59}, ze*(3./40));
    const auto p = math::add_product<Ops>(D4{1.}, z, c.hi);
    const D4 lo = Ops::madd(z, Ops::madd(z*z, tail, e), Ops::madd(ze, c.hi, p.lo));

    // For |x| > 1/2 use twice the half angle. The offset is zero or
    // dominates the correction, so base - hi is exact.
    const D4 units = select(small, 1., select(x.v, 2., 0.));
    // Give sqrt(t) the opposite sign to x once. Both 2*root and the
    // denominator of its correction need the same sign.
    const D4 root = _mm256_xor_pd(s.v, _mm256_andnot_pd(x.v, _mm256_set1_pd(-0.)));
    const D4 y = select(small, x, root+root);
    const D4 ye = select(small, 0., Ops::difference(t, s, s)/root);
    const D4 base = units*math::half_pi;
    const D4 hi = Ops::difference(base, y, p.hi);
    const D4 err = Ops::difference(base - hi, y, p.hi);
    const D4 rest = Ops::difference(units*math::half_pi_low, ye, p.hi);
    const D4 low = Ops::difference(err + rest, y, lo);
    const D4 weight = Ops::madd(z*z, z, D4{acos_grid_floor})*hi;
    const auto bounds = grid::enclose<Ops>(Pair{hi, low}, weight, acos_grid_guard);
    result = bounds.lower;
    return uncertain(bounds) | invalid;
}

// The first 1024 cells are selected by the exponent and top seven
// fraction bits of 1+|x|. The final cell uses pi/2 - atan(1/|x|).
// See accuracy/bounds.py for the reduction and endpoint budget.
inline constexpr double atan_grid_guard = 0x1p-63;

template<class Ops>
RADIX_KERNEL_INLINE unsigned grid_atan(D4 x, D4& result) noexcept {
    // At 2^54 the reciprocal is below half an ulp of pi/2 and the
    // exact pi/2 lies above its rounded high word. Saturate larger
    // magnitudes (including infinity) without slowing adjacent lanes.
    const D4 a = _mm256_min_pd(magnitude(x), _mm256_set1_pd(0x1p54));
    const auto large = _mm256_cmp_pd(a.v, _mm256_set1_pd(255.), _CMP_GE_OQ);
    const D4 s = D4{1.} + D4{_mm256_min_pd(a.v, _mm256_set1_pd(255.))};
    const auto high = _mm256_and_si256(_mm256_castpd_si256(s.v), _mm256_set1_epi64x(-(1LL << 45)));
    const D4 c = D4{_mm256_castsi256_pd(high)} - 1.;
    const auto raw = _mm256_sub_epi64(high, _mm256_set1_epi64x(0x3ff0000000000000LL));
    const auto cell = load_pairs(tables::atan_grid, _mm256_srli_epi64(raw, 44));

    // atan(a) - atan(c) = atan((a-c)/(1+a*c)). Recover the denominator
    // and quotient residuals with FMA. A single reciprocal serves both.
    const auto d = math::add_product<Ops>(select(large, 0., 1.), select(large, 1., c), a);
    const D4 t = select(large, -1., a - c);
    const D4 w = 1./d.hi;
    const D4 q = t*w;
    const D4 low = Ops::difference(Ops::difference(t, q, d.hi), q, d.lo)*w;
    const D4 z = q*q;
    const D4 p = Ops::madd(z, D4{1./5}, D4{-1./3});
    const D4 b = Ops::madd(z, D4{1./9}, D4{-1./7});
    const auto sum = math::fast_sum(cell.head, q);
    const D4 tail = Ops::madd(q*z, Ops::madd(z*z, b, p), low + cell.tail);
    const auto bounds = grid::enclose<Ops>(Pair{sum.hi, sum.lo + tail}, sum.hi, atan_grid_guard);
    result = copy_sign(bounds.lower, x);
    return uncertain(bounds) | _mm256_movemask_pd(_mm256_cmp_pd(x.v, x.v, _CMP_UNORD_Q));
}

template<Op Kernel, class Ops, Op Base = Op::log, bool Reduced = false>
RADIX_KERNEL_INLINE unsigned angle(const D4& y, const D4& x, D4& result, D4 low = 0., D4 ylow = 0.) noexcept {
    const D4 ax = magnitude(x), ay = magnitude(y);
    const auto swap = _mm256_cmp_pd(ay.v, ax.v, _CMP_GT_OQ);
    const D4 n = select(swap, ax, ay), d = select(swap, ay, ax);
    // Zero axes, extreme ratios and nonfinite operands require the scalar
    // sign and exponent rules. This also bounds the Dekker intermediates.
    if constexpr (Kernel == Op::atan) {
        if (!all(_mm256_and_pd(_mm256_cmp_pd(ay.v, _mm256_set1_pd(0x1p-54), _CMP_GE_OQ),
                               _mm256_cmp_pd(ay.v, _mm256_set1_pd(0x1p54), _CMP_LE_OQ)))) return 15;
    } else if constexpr (!Reduced) {
        if (!all(_mm256_and_pd(_mm256_cmp_pd(d.v, _mm256_set1_pd(0x1p970), _CMP_LE_OQ),
                               _mm256_cmp_pd(d.v, _mm256_set1_pd(0x1p-900), _CMP_GE_OQ))) ||
            !all(_mm256_cmp_pd(n.v, (0x1p-54 * d).v, _CMP_GE_OQ))) return 15;
    }
    const auto shift = _mm256_cmp_pd(n.v, ((constants::sqrt2<double> - 1) * d).v, _CMP_GT_OQ);
    auto a = choose(shift, math::fast_sum(0. - d, n), {n, 0.});
    auto b = choose(shift, math::fast_sum(d, n), {d, 0.});
    if constexpr (Reduced) {
        // The complex inverse kernels already bound the input exponents.
        // Both coordinates carry a residual through angle reduction.
        const D4 xlow = _mm256_xor_pd(low.v, _mm256_and_pd(x.v, _mm256_set1_pd(-0.)));
        const D4 u = select(swap, xlow, ylow), v = select(swap, ylow, xlow);
        a.lo = a.lo + select(shift, u - v, u);
        b.lo = b.lo + select(shift, v + u, v);
    } else if constexpr (Base == Op::log1p) {
        // ax is the high word of abs(1+x). Carry the matching low word
        // through (n-d)/(n+d) or n/d before the arctangent series.
        const D4 t = _mm256_xor_pd(low.v, _mm256_and_pd(x.v, _mm256_set1_pd(-0.)));
        a.lo = a.lo + select(swap, t, select(shift, 0. - t, 0.));
        b.lo = b.lo + select(swap, select(shift, t, 0.), t);
    }
    const auto r = math::quotient<Ops>(a, b);
    const auto t = math::atan_small<Ops>(r);
    D4 units = select(shift, 0.5, select(swap, 1., 0.));
    auto subtract = swap;
    if constexpr (Kernel == Op::atan2) {
        units = select(x.v, 2. - units, units);
        subtract = _mm256_xor_pd(swap, x.v);
    }
    constexpr auto base = Base == Op::log1p ? Op::log : Base;
    const auto p = math::offset(units, choose(subtract, negate(t), t));
    const auto v = math::log_result<base, Ops>(p);
    result = copy_sign(v.hi, y);
    return unstable<Ops>(v, r.hi, math::atan_guard * (base == Op::log ? 1. : 2.));
}

template<class Ops>
std::size_t paired_sincos(VectorView<double> x, std::span<double> sine, std::span<double> cosine,
                          Unary<double> sin_fn, Unary<double> cos_fn) noexcept {
    const auto end = x.size() / 4 * 4;
    for (std::size_t i = 0; i < end; i += 4) {
        const auto input = load_group<false>(x, i);
        const auto [r, phase, retry] = reduce_circle(input);
        const auto z = math::raw_product<Ops>(r, r);
        const auto s = math::sine<Ops>(r, z), c = math::cosine<Ops>(z);
        const auto swap = _mm256_castsi256_pd(_mm256_slli_epi64(phase, 63));
        const auto sign = _mm256_castsi256_pd(_mm256_slli_epi64(phase, 62));
        const auto store = [&](Pair value, __m256d flip, std::span<double> out, Unary<double> fallback) {
            const auto v = _mm256_xor_pd(value.hi.v, _mm256_and_pd(flip, _mm256_set1_pd(-0.)));
            _mm256_storeu_pd(out.data() + i, v);
            auto mask = retry | unstable<Ops>(value, r.hi, math::circular_guard);
            while (mask) {
                const auto j = i + std::countr_zero(mask);
                out[j] = fallback(x[j]);
                mask &= mask - 1;
            }
        };
        store(choose(swap, c, s), _mm256_xor_pd(sign, input.v), sine, sin_fn);
        store(choose(swap, s, c), _mm256_xor_pd(sign, swap), cosine, cos_fn);
    }
    return end;
}

}  // namespace radix::backend::avx2
