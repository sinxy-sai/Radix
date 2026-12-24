#pragma once

#include "dispatch.hpp"
#include "atan_grid.hpp"
#include "exp_kernel.hpp"
#include "scaled_exp.hpp"
#include "log_kernel.hpp"
#include "rounding.hpp"
#include "trig_kernel.hpp"

#include <immintrin.h>
#include <bit>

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

// For a rounded step n = 2^Bits*k+i, shift the integer part into
// position to add it directly to the binary64 exponent.
template<unsigned Bits = 5>
struct ExpStep {
    D4 n;
    __m256i i, increment;

    explicit ExpStep(const D4& step) noexcept {
        const D4 encoded = step + math::rounding_bias;
        const auto bits = _mm256_castpd_si256(encoded.v);
        n = encoded - math::rounding_bias;
        i = _mm256_and_si256(bits, _mm256_set1_epi64x((1 << Bits)-1));
        increment = _mm256_slli_epi64(_mm256_xor_si256(bits, i), 52 - Bits);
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

// Each cell occupies one aligned 16-byte load. The first vector holds
// rows 0 and 2, the second rows 1 and 3, so two unpacks restore lane order.
struct TablePair { D4 head, tail; };

RADIX_KERNEL_INLINE TablePair load_pairs(const double* words, unsigned a, unsigned b,
                                         unsigned c, unsigned d) noexcept {
    const auto even = _mm256_set_m128d(_mm_load_pd(words + c), _mm_load_pd(words + a));
    const auto odd = _mm256_set_m128d(_mm_load_pd(words + d), _mm_load_pd(words + b));
    return {_mm256_unpacklo_pd(even, odd), _mm256_unpackhi_pd(even, odd)};
}

RADIX_KERNEL_INLINE TablePair load_pairs(const double* words, __m256i offsets) noexcept {
    return load_pairs(words, _mm256_extract_epi32(offsets, 0), _mm256_extract_epi32(offsets, 2),
                      _mm256_extract_epi32(offsets, 4), _mm256_extract_epi32(offsets, 6));
}

// For a contiguous binary64 log input the integer loads can issue
// independently of the vector reduction. Only the top ten fraction
// bits contribute to the index, even for a lane due for scalar repair.
RADIX_KERNEL_INLINE TablePair log_pairs(const double* input, __m256i fraction) noexcept {
    const auto* words = grid::log_words.data();
    if (input) {
        const auto offset = [](double x) {
            return static_cast<unsigned>(std::bit_cast<std::uint64_t>(x) >> (grid::log_shift - 1)) & 2046u;
        };
        return load_pairs(words, offset(input[0]), offset(input[1]), offset(input[2]), offset(input[3]));
    }
    const auto i = _mm256_srli_epi64(fraction, grid::log_shift);
    return load_pairs(words, _mm256_slli_epi64(i, 1));
}

// The exponent bits become the low bits of a double in [2^52, 2^52+2048).
// Subtract the bias and 2^52 to convert all four exponents exactly.
template<class Ops, bool Power>
RADIX_KERNEL_INLINE auto log_positive(const D4& x, const double* input = nullptr) noexcept {
    const auto bits = _mm256_castpd_si256(x.v);
    const auto exponents = _mm256_srli_epi64(bits, 52);
    const auto encoded = _mm256_or_si256(exponents, _mm256_set1_epi64x(0x4330000000000000LL));
    const D4 k = D4{_mm256_castsi256_pd(encoded)} - (0x1p52 + 1023);
    const auto fraction = _mm256_and_si256(bits, _mm256_set1_epi64x(0xfffffffffffffLL));
    constexpr auto one = Ops::fused ? grid::scaled_one : math::scaled_one;
    constexpr auto mask = Ops::fused ? grid::log_mask : math::log_mask;
    const D4 scaled = _mm256_castsi256_pd(_mm256_or_si256(fraction, _mm256_set1_epi64x(one)));
    TablePair cell;
    if constexpr (Ops::fused) {
        cell = log_pairs(input, fraction);
    } else {
        const auto i = _mm256_srli_epi64(fraction, math::log_shift);
        cell = {gather(tables::log_packed, i), gather(tables::log_lo, i)};
    }
    const D4 j = _mm256_andnot_pd(_mm256_castsi256_pd(_mm256_set1_epi64x(mask)), cell.head.v);
    if constexpr (Ops::fused)
        return grid::logarithm<Ops>(k, scaled, j, cell.head - j, cell.tail);
    else
        return math::log_kernel<Ops, Power>(k, scaled, j, cell.head - j, cell.tail);
}

// A set bit requests scalar repair for that lane only.
inline unsigned uncertain(const grid::Endpoints<D4>& b) noexcept {
    return _mm256_movemask_pd(_mm256_cmp_pd(b.lower.v, b.upper.v, _CMP_NEQ_UQ));
}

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

// A binary32 input has only 23 stored fraction bits. Extract its index
// before widening, then evaluate in binary64 and test binary32 endpoints.
// The split table also keeps both base words zero in the cells around 1.
// The table remainder is at most 0.0012, the direct remainder at most 1/256.
// Separate bounds avoid unnecessary scalar repairs after table reduction.
inline constexpr double float_log_guard = 0x1p-44;
inline constexpr double float_log_direct_guard = 0x1p-41;

template<class Ops, class V>
RADIX_KERNEL_INLINE V float_log_value(V r, V base, V tail) noexcept {
    const V r2 = r*r;
    const V a = Ops::madd(r, V{1./3}, V{-1./2});
    const V b = Ops::madd(r, V{1./5}, V{-1./4});
    return (base + r) + Ops::madd(r2, Ops::madd(r2, b, a), tail);
}

// Shift [min normal, +inf) into [INT32_MIN, -0x01000000).
RADIX_KERNEL_INLINE __m128i positive_normals(__m128i bits) noexcept {
    return _mm_cmpgt_epi32(_mm_set1_epi32(-0x01000000), _mm_add_epi32(bits, _mm_set1_epi32(0x7f800000)));
}

template<int N>
RADIX_KERNEL_INLINE unsigned store_float_log(__m128 value, __m128 ok, float* out) noexcept {
    if constexpr (N == 4) {
        _mm_storeu_ps(out, value);
    } else {
        _mm_storeu_si64(out, _mm_castps_si128(value));
        if constexpr (N == 3) _mm_store_ss(out + 2, _mm_movehl_ps(value, value));
    }
    return ~_mm_movemask_ps(ok) & ((1u << N) - 1);
}

struct FloatLogResult { __m128 value, equal; };

RADIX_KERNEL_INLINE FloatLogResult round_float_log(D4 y, double guard = float_log_guard) noexcept {
    const auto lower = _mm256_cvtpd_ps((y * (1. - guard)).v);
    const auto upper = _mm256_cvtpd_ps((y * (1. + guard)).v);
    return {lower, _mm_cmpeq_ps(lower, upper)};
}

template<class Ops, int N>
RADIX_KERNEL_INLINE unsigned direct_float_log(__m128 input, float* out) noexcept {
    const auto d = _mm_sub_ps(input, _mm_set1_ps(1.f));
    const D4 r = _mm256_cvtps_pd(d);
    const auto result = round_float_log(float_log_value<Ops>(r, D4{0.}, D4{0.}), float_log_direct_guard);
    return store_float_log<N>(result.value, result.equal, out);
}

// Integer ordering on the positive interval excludes subnormals and NaNs
// before subtraction, even when the group contains exceptional values.
template<int N = 4>
RADIX_KERNEL_INLINE bool near_one(__m128i bits) noexcept {
    constexpr int lo = std::bit_cast<int>(1.f - static_cast<float>(grid::direct_limit));
    constexpr int hi = std::bit_cast<int>(1.f + static_cast<float>(grid::direct_limit));
    const auto near = _mm_and_si128(_mm_cmpgt_epi32(bits, _mm_set1_epi32(lo - 1)),
                                    _mm_cmpgt_epi32(_mm_set1_epi32(hi + 1), bits));
    return _mm_movemask_ps(_mm_castsi128_ps(near)) == ((1 << N) - 1);
}

template<class Ops>
RADIX_KERNEL_INLINE D4 float_log_table(__m128i bits, __m128i bias, TablePair cell) noexcept {
    const auto frac = _mm_and_si128(bits, _mm_set1_epi32(0x7fffff));
    const auto scaled = _mm_or_si128(frac, _mm_set1_epi32((127 - 10) << 23));
    const D4 m = _mm256_cvtps_pd(_mm_castsi128_ps(scaled));
    const D4 k = _mm256_cvtepi32_pd(_mm_sub_epi32(_mm_srli_epi32(bits, 23), bias));
    const D4 j = _mm256_andnot_pd(_mm256_castsi256_pd(_mm256_set1_epi64x(grid::log_mask)), cell.head.v);
    const D4 base = Ops::madd(k, D4{grid::high}, cell.head-j);
    const D4 tail = Ops::madd(k, D4{grid::low}, cell.tail);
    const D4 r = Ops::madd(m, j, D4{-1.});
    return float_log_value<Ops>(r, base, tail);
}

// Handle only mixed groups here. A positive subnormal is f * 2^-149,
// where the fraction f is exactly representable as a binary32 integer.
template<class Ops, int N>
RADIX_KERNEL_INLINE unsigned mixed_float_log(__m128i input, __m128i valid, float* out) noexcept {
    const auto zero = _mm_setzero_si128();
    const auto tiny = _mm_and_si128(_mm_cmpgt_epi32(input, zero),
                                    _mm_cmpgt_epi32(_mm_set1_epi32(0x00800000), input));
    const auto normalized = _mm_cvtepi32_ps(_mm_and_si128(input, tiny));
    const auto bits = _mm_blendv_epi8(input, _mm_castps_si128(normalized), tiny);
    const auto bias = _mm_blendv_epi8(_mm_set1_epi32(127), _mm_set1_epi32(127 + 149), tiny);
    const auto index = _mm_and_si128(_mm_srli_epi32(bits, 12), _mm_set1_epi32(2046));
    const auto* table = grid::log_words.data();
    const auto a = _mm_load_pd(table + _mm_cvtsi128_si32(index));
    const auto b = _mm_load_pd(table + _mm_extract_epi32(index, 1));
    const auto c = N > 2 ? _mm_load_pd(table + _mm_extract_epi32(index, 2)) : a;
    const auto d = N > 3 ? _mm_load_pd(table + _mm_extract_epi32(index, 3)) : c;
    const auto even = _mm256_set_m128d(c, a);
    const auto odd = _mm256_set_m128d(d, b);
    const TablePair cell{_mm256_unpacklo_pd(even, odd), _mm256_unpackhi_pd(even, odd)};
    const auto bounds = round_float_log(float_log_table<Ops>(bits, bias, cell));
    const auto finite = _mm_castsi128_ps(_mm_or_si128(valid, tiny));

    // Both zeros give -infinity. Quiet NaNs in place and preserve their payloads.
    const auto abs = _mm_and_si128(input, _mm_set1_epi32(0x7fffffff));
    const auto inf = _mm_set1_epi32(0x7f800000);
    const auto nan = _mm_cmpgt_epi32(abs, inf);
    auto special = _mm_blendv_epi8(inf, _mm_set1_epi32(0x7fc00000), _mm_srai_epi32(input, 31));
    special = _mm_blendv_epi8(special, _mm_set1_epi32(-0x00800000), _mm_cmpeq_epi32(abs, zero));
    special = _mm_blendv_epi8(special, _mm_or_si128(input, _mm_set1_epi32(0x00400000)), nan);
    const auto result = _mm_blendv_ps(_mm_castsi128_ps(special), bounds.value, finite);
    const auto ok = _mm_or_ps(bounds.equal, _mm_andnot_ps(finite, _mm_castsi128_ps(_mm_set1_epi32(-1))));
    return store_float_log<N>(result, ok, out);
}

// The low-level prefix exposes retries to its caller. The public float array
// path can supply special results directly and handle direct runs separately.
template<class Ops, int N = 4, bool Specials = false, bool Direct = true>
RADIX_KERNEL_INLINE unsigned float_log(const float* x, float* out) noexcept {
    static_assert(N == 3 || N == 4);
    __m128 input;
    if constexpr (N == 4) input = _mm_loadu_ps(x);
    else {
        const auto pair = _mm_castsi128_ps(_mm_loadu_si64(x));
        input = _mm_movelh_ps(pair, _mm_set1_ps(x[2]));
    }
    const auto bits = _mm_castps_si128(input);
    if constexpr (Direct) {
        if (near_one(bits)) return direct_float_log<Ops, N>(input, out);
    }
    const auto valid = positive_normals(bits);
    if constexpr (Specials) {
        if (_mm_movemask_ps(_mm_castsi128_ps(valid)) != 15)
            return mixed_float_log<Ops, N>(bits, valid, out);
    }
    const auto offset = [](float v) { return (std::bit_cast<unsigned>(v) >> 12) & 2046u; };
    const auto* words = grid::log_words.data();
    TablePair cell;
    if constexpr (N == 4) {
        cell = load_pairs(words, offset(x[0]), offset(x[1]), offset(x[2]), offset(x[3]));
    } else {
        // Reuse loaded cells for repeated lanes. Some compilers otherwise
        // issue four independent lookups even for three inputs.
        const auto a = _mm_load_pd(words + offset(x[0]));
        const auto b = _mm_load_pd(words + offset(x[1]));
        const auto c = _mm_load_pd(words + offset(x[2]));
        const auto even = _mm256_set_m128d(c, a);
        const auto odd = _mm256_set_m128d(c, b);
        cell = {_mm256_unpacklo_pd(even, odd), _mm256_unpackhi_pd(even, odd)};
    }
    const auto bounds = round_float_log(float_log_table<Ops>(bits, _mm_set1_epi32(127), cell));
    auto ok = bounds.equal;
    // The generic prefix API must still call its supplied fallback for invalid inputs.
    if constexpr (!Specials) ok = _mm_and_ps(_mm_castsi128_ps(valid), ok);
    return store_float_log<N>(bounds.value, ok, out);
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

template<Op Kernel, class Ops>
RADIX_KERNEL_INLINE unsigned circular(const D4& x, D4& result) noexcept {
    const D4 ax = magnitude(x);
    if (!all(_mm256_cmp_pd(ax.v, _mm256_set1_pd(0x1p20), _CMP_LT_OQ))) return 15;
    const D4 encoded = ax * math::two_over_pi + math::rounding_bias;
    const auto r = math::subtract_quadrants(ax, encoded - math::rounding_bias);
    if (!all(_mm256_or_pd(_mm256_cmp_pd(ax.v, _mm256_set1_pd(1.), _CMP_LE_OQ),
                          _mm256_cmp_pd(magnitude(r.hi), _mm256_set1_pd(0x1p-27), _CMP_GE_OQ))))
        return 15;  // Need fixed-point reduction.
    const auto z = math::raw_product<Ops>(r, r);
    const auto phase = _mm256_add_epi64(_mm256_castpd_si256(encoded.v), _mm256_set1_epi64x(Kernel == Op::cos));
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
    if constexpr (Kernel != Op::cos) sign = _mm256_xor_pd(sign, x.v);
    result = _mm256_xor_pd(result.v, _mm256_and_pd(sign, _mm256_set1_pd(-0.0)));
    return unstable<Ops>(value, r.hi, math::circular_guard);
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

template<Op Kernel, class Ops>
RADIX_KERNEL_INLINE unsigned angle(const D4& y, const D4& x, D4& result) noexcept {
    const D4 ax = magnitude(x), ay = magnitude(y);
    const auto swap = _mm256_cmp_pd(ay.v, ax.v, _CMP_GT_OQ);
    const D4 n = select(swap, ax, ay), d = select(swap, ay, ax);
    // Zero axes, extreme ratios and nonfinite operands require the scalar
    // sign and exponent rules. This also bounds the Dekker intermediates.
    if constexpr (Kernel == Op::atan) {
        if (!all(_mm256_and_pd(_mm256_cmp_pd(ay.v, _mm256_set1_pd(0x1p-54), _CMP_GE_OQ),
                               _mm256_cmp_pd(ay.v, _mm256_set1_pd(0x1p54), _CMP_LE_OQ)))) return 15;
    } else {
        if (!all(_mm256_and_pd(_mm256_cmp_pd(d.v, _mm256_set1_pd(0x1p970), _CMP_LE_OQ),
                               _mm256_cmp_pd(d.v, _mm256_set1_pd(0x1p-900), _CMP_GE_OQ))) ||
            !all(_mm256_cmp_pd(n.v, (0x1p-54 * d).v, _CMP_GE_OQ))) return 15;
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
    result = copy_sign(v.hi, y);
    return unstable<Ops>(v, r.hi, math::atan_guard);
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
        D4 x = load_group<two_inputs>(a, i), y = 0., result = 0.;
        if constexpr (two_inputs) y = load_group<true>(b, i);
        unsigned retry;
        if constexpr (Ops::fused && Kernel == Op::log && std::same_as<T, float>)
            retry = float_log<Ops>(a.data() + i, out.data() + i);
        else if constexpr (Kernel == Op::sin || Kernel == Op::cos || Kernel == Op::tan)
            retry = circular<Kernel, Ops>(x, result);
        else if constexpr (Ops::fused && Kernel == Op::acos)
            retry = fused_acos<Ops>(x, result);
        else if constexpr (Kernel == Op::asin || Kernel == Op::acos)
            retry = inverse<Kernel, Ops>(x, result);
        else if constexpr (Ops::fused && Kernel == Op::atan)
            retry = grid_atan<Ops>(x, result);
        else if constexpr (Kernel == Op::atan || Kernel == Op::atan2)
            retry = angle<Kernel, Ops>(x, Kernel == Op::atan ? D4{1.} : y, result);
        else if constexpr (Ops::fused && (Kernel == Op::log || Kernel == Op::log2 || Kernel == Op::log10)) {
            if constexpr (std::same_as<T, double>) retry = grid_log<Kernel, Ops>(x, result, a.data() + i);
            else retry = grid_log<Kernel, Ops>(x, result, nullptr);
        } else if constexpr (Ops::fused)
            retry = grid_prefix<Kernel, Ops>(x, y, result);
        else if constexpr (Kernel == Op::exp || Kernel == Op::exp2 || Kernel == Op::expm1)
            retry = exponential<Kernel, Ops>(x, result) ? 0 : 15;
        else
            retry = logarithmic<Kernel, Ops>(x, y, result) ? 0 : 15;
        if constexpr (std::same_as<T, double>) {
            _mm256_storeu_pd(out.data() + i, result.v);
        } else if constexpr (!(Ops::fused && Kernel == Op::log)) {
            _mm_storeu_ps(out.data() + i, _mm256_cvtpd_ps(result.v));
        }
        while (retry) {
            const auto j = i + std::countr_zero(retry);
            if constexpr (two_inputs)
                out[j] = binary(a[a.size() == 1 ? 0 : j], b[b.size() == 1 ? 0 : j]);
            else out[j] = unary(a[j]);
            retry &= retry-1;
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
