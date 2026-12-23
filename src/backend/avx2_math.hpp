#pragma once

#include "dispatch.hpp"
#include "exp_kernel.hpp"
#include "log_kernel.hpp"
#include "trig_kernel.hpp"

#include <immintrin.h>

namespace radix::backend::avx2 {

// A four-lane value lets the compensated kernels keep exactly the same
// operations, including scalar constants, for both input precisions.
struct D4 {
    __m256d v;
    D4() = default;
    D4(__m256d x) noexcept : v(x) {}
    D4(double x) noexcept : v(_mm256_set1_pd(x)) {}
    friend D4 operator+(const D4& x, const D4& y) noexcept { return _mm256_add_pd(x.v, y.v); }
    friend D4 operator-(const D4& x, const D4& y) noexcept { return _mm256_sub_pd(x.v, y.v); }
    friend D4 operator*(const D4& x, const D4& y) noexcept { return _mm256_mul_pd(x.v, y.v); }
    friend D4 operator/(const D4& x, const D4& y) noexcept { return _mm256_div_pd(x.v, y.v); }
};

inline D4 select(__m256d mask, const D4& yes, const D4& no) noexcept {
    return _mm256_blendv_pd(no.v, yes.v, mask);
}

inline __m256d magnitude(const D4& x) noexcept {
    return _mm256_andnot_pd(_mm256_set1_pd(-0.0), x.v);
}

inline bool all(__m256d mask) noexcept { return _mm256_movemask_pd(mask) == 15; }

inline D4 gather(const double* table, __m256i i) noexcept {
    return _mm256_i64gather_pd(table, i, 8);
}

// For a rounded step n = 32*k+i the low five bits give i. Clearing
// them and shifting by 47 produces the exponent increment for 2^k.
struct ExpStep {
    D4 n;
    __m256i i, increment;

    explicit ExpStep(const D4& step) noexcept {
        const D4 encoded = step + math::rounding_bias;
        const auto bits = _mm256_castpd_si256(encoded.v);
        n = encoded - math::rounding_bias;
        i = _mm256_and_si256(bits, _mm256_set1_epi64x(31));
        increment = _mm256_slli_epi64(_mm256_xor_si256(bits, i), 52 - 5);
    }

    // Callers exclude overflow and subnormal scaling. For expm1 near
    // zero the increment itself is zero, preserving subnormals and -0.
    D4 scale(const D4& x) const noexcept {
        return _mm256_castsi256_pd(_mm256_add_epi64(_mm256_castpd_si256(x.v), increment));
    }

    D4 inverse() const noexcept {
        return _mm256_castsi256_pd(_mm256_sub_epi64(_mm256_set1_epi64x(0x3ff0000000000000LL), increment));
    }
};

// The exponent bits become the low bits of a double in [2^52, 2^52+2048).
// Subtract the bias and 2^52 to convert all four exponents exactly.
template<class Ops, bool Power>
RADIX_KERNEL_INLINE math::Split<D4> log_positive(const D4& x) noexcept {
    const auto bits = _mm256_castpd_si256(x.v);
    const auto exponents = _mm256_srli_epi64(bits, 52);
    const auto encoded = _mm256_or_si256(exponents, _mm256_set1_epi64x(0x4330000000000000LL));
    const D4 k = D4{_mm256_castsi256_pd(encoded)} - (0x1p52 + 1023);
    const auto fraction = _mm256_and_si256(bits, _mm256_set1_epi64x(0xfffffffffffffLL));
    const D4 scaled = _mm256_castsi256_pd(_mm256_or_si256(fraction, _mm256_set1_epi64x(math::scaled_one)));
    const auto i = _mm256_srli_epi64(fraction, math::log_shift);
    const D4 packed = gather(tables::log_packed, i);
    const D4 j = _mm256_andnot_pd(_mm256_castsi256_pd(_mm256_set1_epi64x(math::log_mask)), packed.v);
    return math::log_kernel<Ops, Power>(k, scaled, j, packed - j, gather(tables::log_lo, i));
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
            const auto tiny = _mm256_cmp_pd(magnitude(x), _mm256_set1_pd(0x1p-54), _CMP_LT_OQ);
            direct = select(tiny, x, l.hi);
            if (all(small)) { result = direct; return true; }
        }
        u = math::sum(D4{1.0}, x);
    }
    const auto valid = _mm256_and_pd(_mm256_cmp_pd(u.hi.v, _mm256_set1_pd(0x1p-1022), _CMP_GE_OQ),
                                     _mm256_cmp_pd(u.hi.v, _mm256_set1_pd(constants::infinity<double>), _CMP_LT_OQ));
    if (!all(valid)) return false;
    if constexpr (Kernel == Op::pow) {
        // Common broadcast exponents can skip both table lookups.
        if (all(_mm256_cmp_pd(y.v, _mm256_permute4x64_pd(y.v, 0), _CMP_EQ_OQ))) {
            const double e = _mm_cvtsd_f64(_mm256_castpd256_pd128(y.v));
            if (e == 2.) { result = x * x; return true; }
            if (e == 0.5) { result = _mm256_sqrt_pd(x.v); return true; }
            if (e == -1.) { result = 1. / x; return true; }
            if (e == 1.) { result = x; return true; }
            if (e == 0.) { result = 1.; return true; }
        }
    }
    const auto l = log_positive<Ops, Kernel == Op::pow>(u.hi);
    if constexpr (Kernel == Op::log || Kernel == Op::log2 || Kernel == Op::log10)
        result = math::log_result<Kernel, Ops>(l);
    if constexpr (Kernel == Op::log1p)
        result = select(small, direct, l.hi + (l.lo + u.lo / u.hi));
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
        result = step.scale(math::pow_kernel<Ops>(p, step.n,
            gather(tables::exp_hi, step.i), gather(tables::exp_lo, step.i)).hi);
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
    result = step.scale(m.hi);
    if constexpr (minus_one)
        result = select(_mm256_cmp_pd(magnitude(x), _mm256_set1_pd(0x1p-55), _CMP_LT_OQ), x, result);
    if constexpr (!two) {
        const auto halfway = _mm256_cmp_pd(x.v, _mm256_set1_pd(math::exp_halfway<Kernel>), _CMP_EQ_OQ);
        result = select(halfway, math::exp_successor<Kernel>, result);
    }
    return true;
}

// If any lane is too close to a midpoint, let the scalar path refine it.
template<class Ops>
RADIX_KERNEL_INLINE bool stable(const math::Split<D4>& value, const D4& reduced, double guard) noexcept {
    const auto previous = _mm256_sub_epi64(_mm256_castpd_si256(magnitude(value.hi)), _mm256_set1_epi64x(1));
    const D4 unit = _mm256_castsi256_pd(_mm256_and_si256(previous, _mm256_set1_epi64x(0x7ff0000000000000LL)));
    return all(_mm256_cmp_pd(magnitude(value.lo), math::midpoint_limit<Ops>(unit, reduced, guard).v, _CMP_LT_OQ));
}

template<Op Kernel, class Ops>
RADIX_KERNEL_INLINE bool circular(const D4& x, D4& result) noexcept {
    const D4 ax = magnitude(x);
    if (!all(_mm256_cmp_pd(ax.v, _mm256_set1_pd(0x1p20), _CMP_LT_OQ))) return false;
    const D4 encoded = ax * math::two_over_pi + math::rounding_bias;
    const auto r = math::subtract_quadrants(ax, encoded - math::rounding_bias);
    if (!all(_mm256_or_pd(_mm256_cmp_pd(ax.v, _mm256_set1_pd(1.), _CMP_LE_OQ),
                          _mm256_cmp_pd(magnitude(r.hi), _mm256_set1_pd(0x1p-27), _CMP_GE_OQ))))
        return false;  // Need fixed-point reduction.
    const auto z = math::raw_product<Ops>(r, r);
    const auto s = math::sine<Ops>(r, z), c = math::cosine<Ops>(z);
    const auto phase = _mm256_add_epi64(_mm256_castpd_si256(encoded.v), _mm256_set1_epi64x(Kernel == Op::cos));
    const auto swap = _mm256_castsi256_pd(_mm256_slli_epi64(phase, 63));
    auto sign = _mm256_castsi256_pd(_mm256_slli_epi64(phase, 62));
    math::Split<D4> value{select(swap, c.hi, s.hi), select(swap, c.lo, s.lo)};
    if constexpr (Kernel == Op::tan) {
        const math::Split<D4> b{select(swap, s.hi, c.hi), select(swap, s.lo, c.lo)};
        value = math::quotient<Ops>(value, b);
        sign = swap;
    }
    if (!stable<Ops>(value, r.hi, math::circular_guard)) return false;
    result = value.hi;
    if constexpr (Kernel != Op::cos) sign = _mm256_xor_pd(sign, x.v);
    result = _mm256_xor_pd(result.v, _mm256_and_pd(sign, _mm256_set1_pd(-0.0)));
    return true;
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
RADIX_KERNEL_INLINE bool inverse(const D4& x, D4& result) noexcept {
    const D4 ax = magnitude(x);
    if (!all(_mm256_cmp_pd(ax.v, _mm256_set1_pd(1.), _CMP_LT_OQ))) return false;
    const auto small = _mm256_cmp_pd(ax.v, _mm256_set1_pd(0.5), _CMP_LE_OQ);
    const D4 t = (1. - ax) * 0.5;
    const auto root = math::corrected_root<Ops>(t, D4{_mm256_sqrt_pd(t.v)});
    const auto r = choose(small, {ax, 0.}, root);
    const auto a = math::asin_small<Ops>(r);
    Pair v;
    if constexpr (Kernel == Op::acos) {
        const auto units = select(small, 1., select(x.v, 2., 0.));
        const auto scale = select(_mm256_xor_pd(small, x.v), -1., 1.) * select(small, 1., 2.);
        v = math::offset(units, Pair{scale * a.hi, scale * a.lo});
    } else {
        const auto scale = select(small, 1., -2.);
        v = math::offset(select(small, 0., 1.), Pair{scale * a.hi, scale * a.lo});
    }
    if (!stable<Ops>(v, r.hi, math::asin_guard)) return false;
    result = Kernel == Op::acos ? v.hi : copy_sign(v.hi, x);
    return true;
}

template<Op Kernel, class Ops>
RADIX_KERNEL_INLINE bool angle(const D4& y, const D4& x, D4& result) noexcept {
    const D4 ax = magnitude(x), ay = magnitude(y);
    const auto swap = _mm256_cmp_pd(ay.v, ax.v, _CMP_GT_OQ);
    const D4 n = select(swap, ax, ay), d = select(swap, ay, ax);
    // Zero axes, extreme ratios and nonfinite operands require the scalar
    // sign and exponent rules. This also bounds the Dekker intermediates.
    if constexpr (Kernel == Op::atan) {
        if (!all(_mm256_and_pd(_mm256_cmp_pd(ay.v, _mm256_set1_pd(0x1p-54), _CMP_GE_OQ),
                               _mm256_cmp_pd(ay.v, _mm256_set1_pd(0x1p54), _CMP_LE_OQ)))) return false;
    } else {
        if (!all(_mm256_and_pd(_mm256_cmp_pd(d.v, _mm256_set1_pd(0x1p970), _CMP_LE_OQ),
                               _mm256_cmp_pd(d.v, _mm256_set1_pd(0x1p-900), _CMP_GE_OQ))) ||
            !all(_mm256_cmp_pd(n.v, (0x1p-54 * d).v, _CMP_GE_OQ))) return false;
    }
    const auto shift = _mm256_cmp_pd(n.v, ((constants::sqrt2<double> - 1) * d).v, _CMP_GT_OQ);
    const auto a = choose(shift, math::fast_sum(0. - d, n), {n, 0.});
    const auto b = choose(shift, math::fast_sum(d, n), {d, 0.});
    const auto r = math::quotient<Ops>(a, b);
    const auto t = math::atan_small<Ops>(r);
    D4 units = select(shift, 0.5, select(swap, 1., 0.));
    auto subtract = swap;
    if constexpr (Kernel == Op::atan2) {
        units = select(x.v, 2. - units, units);
        subtract = _mm256_xor_pd(swap, x.v);
    }
    const auto v = math::offset(units, choose(subtract, negate(t), t));
    if (!stable<Ops>(v, r.hi, math::atan_guard)) return false;
    result = copy_sign(v.hi, y);
    return true;
}

template<bool Broadcast, Real T>
D4 load_group(VectorView<T> a, std::size_t i) noexcept {
    if constexpr (Broadcast) {
        if (a.size() == 1) return static_cast<double>(a[0]);
    }
    if constexpr (std::same_as<T, float>) return _mm256_cvtps_pd(_mm_loadu_ps(a.data() + i));
    else return _mm256_loadu_pd(a.data() + i);
}

template<Op Kernel, class Ops, Real T>
std::size_t math_prefix(VectorView<T> a, VectorView<T> b, std::span<T> out,
                        Unary<T> unary, Binary<T> binary) noexcept {
    constexpr bool two_inputs = Kernel == Op::pow || Kernel == Op::atan2;
    const auto end = out.size() / 4 * 4;
    for (std::size_t i = 0; i < end; i += 4) {
        D4 x = load_group<two_inputs>(a, i), y = 0., result;
        if constexpr (two_inputs) y = load_group<true>(b, i);
        bool complete;
        if constexpr (Kernel == Op::sin || Kernel == Op::cos || Kernel == Op::tan)
            complete = circular<Kernel, Ops>(x, result);
        else if constexpr (Kernel == Op::asin || Kernel == Op::acos)
            complete = inverse<Kernel, Ops>(x, result);
        else if constexpr (Kernel == Op::atan || Kernel == Op::atan2)
            complete = angle<Kernel, Ops>(x, Kernel == Op::atan ? D4{1.} : y, result);
        else if constexpr (Kernel == Op::exp || Kernel == Op::exp2 || Kernel == Op::expm1)
            complete = exponential<Kernel, Ops>(x, result);
        else
            complete = logarithmic<Kernel, Ops>(x, y, result);
        if (!complete) {
            for (std::size_t j = i; j < i + 4; ++j) {
                if constexpr (two_inputs)
                    out[j] = binary(a[a.size() == 1 ? 0 : j], b[b.size() == 1 ? 0 : j]);
                else out[j] = unary(a[j]);
            }
        } else if constexpr (std::same_as<T, float>) {
            _mm_storeu_ps(out.data() + i, _mm256_cvtpd_ps(result.v));
        } else {
            _mm256_storeu_pd(out.data() + i, result.v);
        }
    }
    return end;
}

template<class Ops, Real T>
std::size_t elementary_prefix(Op op, VectorView<T> a, VectorView<T> b, std::span<T> out,
                              Unary<T> fallback, Binary<T> binary) noexcept {
    switch (op) {
        case Op::sin: return math_prefix<Op::sin, Ops>(a, b, out, fallback, binary);
        case Op::cos: return math_prefix<Op::cos, Ops>(a, b, out, fallback, binary);
        case Op::tan: return math_prefix<Op::tan, Ops>(a, b, out, fallback, binary);
        case Op::asin: return math_prefix<Op::asin, Ops>(a, b, out, fallback, binary);
        case Op::acos: return math_prefix<Op::acos, Ops>(a, b, out, fallback, binary);
        case Op::atan: return math_prefix<Op::atan, Ops>(a, b, out, fallback, binary);
        case Op::atan2: return math_prefix<Op::atan2, Ops>(a, b, out, fallback, binary);
        case Op::exp: return math_prefix<Op::exp, Ops>(a, b, out, fallback, binary);
        case Op::expm1: return math_prefix<Op::expm1, Ops>(a, b, out, fallback, binary);
        case Op::exp2: return math_prefix<Op::exp2, Ops>(a, b, out, fallback, binary);
        case Op::log: return math_prefix<Op::log, Ops>(a, b, out, fallback, binary);
        case Op::log2: return math_prefix<Op::log2, Ops>(a, b, out, fallback, binary);
        case Op::log10: return math_prefix<Op::log10, Ops>(a, b, out, fallback, binary);
        case Op::log1p: return math_prefix<Op::log1p, Ops>(a, b, out, fallback, binary);
        case Op::pow: return math_prefix<Op::pow, Ops>(a, b, out, fallback, binary);
        default: return 0;
    }
}

template<Real T>
std::size_t fused_prefix(Op op, VectorView<T> a, VectorView<T> b, std::span<T> out,
                         Unary<T> fallback, Binary<T> binary) noexcept;

}  // namespace radix::backend::avx2
