#ifdef RADIX_HAS_FMA
#include "kernels/fma_ops.hpp"
#endif
#include "scalar_math.hpp"
#include <array>

namespace radix::elementary::detail {

#ifdef RADIX_HAS_FMA
using Ops = backend::math::Fused;

// Resolved AVX2/FMA calls only. The endpoint test is checked in accuracy/bounds.py.
inline constexpr double short_acos_limit = 0x1.f8p-1;  // 63/64
inline constexpr double short_acos_guard = 0x1p-60;

namespace {
std::uint64_t cell_index(std::uint64_t bits) noexcept {
    return (0x3ff0000000000000ULL - bits) >> 46;
}

// For 63/64 < |x| < 1, z = (1-|x|)/2 is exact and below 1/128.
// Approximate (asin(sqrt(z))/sqrt(z)-1)/z and correct sqrt in parallel.
inline constexpr double edge_coeff[] {
    0x1.5555555555555p-3, 0x1.3333333333333p-4, 0x1.6db6db6db6db7p-5, 0x1.f1c71c71c71c7p-6,
    0x1.6e8ba2e8ba2e9p-6, 0x1.1c4ec4ec4ec4fp-6, 0x1.c99999999999ap-7, 0x1.7a87878787878p-7
};
inline constexpr double edge_guard = 0x1p-51;
inline constexpr double edge_floor = 0x1p-97;

bool edge_acos(__m128d x, __m128d a, __m128d& result) noexcept {
    const auto zero = _mm_setzero_pd();
    const auto z = _mm_mul_pd(_mm_set1_pd(.5), _mm_sub_pd(_mm_set1_pd(1.), a));
    const auto s = _mm_xor_pd(_mm_sqrt_pd(z), _mm_and_pd(x, _mm_set1_pd(-0.)));
    const auto correction = _mm_div_pd(_mm_fnmadd_pd(s, s, z), s);
    const auto linear = [&](int i) {
        return _mm_fmadd_pd(z, _mm_set1_pd(edge_coeff[i + 1]), _mm_set1_pd(edge_coeff[i]));
    };
    const auto z2 = _mm_mul_pd(z, z);
    const auto p = _mm_fmadd_pd(_mm_mul_pd(z2, z2), _mm_fmadd_pd(z2, linear(6), linear(4)),
                                _mm_fmadd_pd(z2, linear(2), linear(0)));
    // For x < 0 add pi to the signed 2*s, keeping the addition residual.
    const auto base = _mm_blendv_pd(zero, _mm_set1_pd(pi), x);
    const auto low = _mm_blendv_pd(zero, _mm_set1_pd(2 * math::half_pi_low), x);
    const auto y = _mm_add_pd(s, s);
    const auto head = _mm_add_pd(base, y);
    const auto error = _mm_add_pd(_mm_sub_pd(base, head), y);
    const auto rest = _mm_fmadd_pd(_mm_mul_pd(y, z), p, _mm_add_pd(_mm_add_pd(error, low), correction));
    const auto guard = _mm_fmadd_pd(z, _mm_set1_pd(edge_guard), _mm_set1_pd(edge_floor));
    const auto margin = _mm_mul_pd(head, guard);
    result = _mm_add_pd(head, _mm_sub_pd(rest, margin));
    const auto upper = _mm_add_pd(head, _mm_add_pd(rest, margin));
    return !_mm_movemask_pd(_mm_cmpneq_pd(result, upper));
}
}  // namespace

// Expand the final rotated sine directly, without forming two series
// for sin(t) and cos(t). The four additional coefficients fit alongside
// each split rotation in one 64-byte cache line.
struct RotationCell {
    Pair s, c;
    double c3, c4, c5, c6;
};
alignas(64) constexpr auto rotation_cells = [] {
    std::array<RotationCell, 512> values{};
    for (int i = 0; i < 512; ++i) {
        const auto [s,c] = backend::tables::rotations[i];
        values[i] = {s, c, -c.hi/6, s.hi/24, c.hi/120, -s.hi/720};
    }
    return values;
}();

inline constexpr double native_rotation_guard = 0x1p-64;
inline constexpr double native_tangent_guard = 0x1p-72;

template<backend::Op Kernel>
double short_rotation(double x) noexcept {
    constexpr bool cosine = Kernel == backend::Op::cos;
    const double a = std::abs(x);
    if (!(a <= 4096. && a >= 0x1p-7)) return circular<Kernel, Ops>(x);
    const double code = Ops::madd(a, 256 * math::two_over_pi, math::rounding_bias);
    const auto index = std::bit_cast<std::uint64_t>(code) + (cosine ? 256 : 0);
    const auto r = table_remainder<Ops>(a, code - math::rounding_bias);
    const double t = r.hi, z = t*t;
    if constexpr (Kernel == backend::Op::tan) {
        // Divide numerator and denominator by cos(t). A single small
        // tangent supplies both. Keep the low word through the quotient.
        const auto [s,c] = backend::tables::rotations[index & 511];
        const double p = Ops::madd(z, Ops::madd(z, 17./315, 2./15), 1./3);
        const auto u = math::fast_sum(t, Ops::madd(z*t, p, r.lo));
        const auto num = math::add_product<Ops>(s.hi, c.hi, u.hi);
        const auto den = math::add_product<Ops>(c.hi, -s.hi, u.hi);
        if (std::abs(den.hi) >= 0x1p-16) {
            const double inv = 1. / den.hi;
            const double q = num.hi * inv;
            const double dn = num.lo + Ops::madd(c.hi, u.lo, Ops::madd(c.lo, u.hi, s.lo));
            const double dd = den.lo + Ops::madd(-s.hi, u.lo, Ops::madd(-s.lo, u.hi, c.lo));
            const double e = Ops::madd(-q, den.hi, num.hi) + Ops::madd(-q, dd, dn);
            const double g = (1. + std::abs(q)) * native_tangent_guard;
            const double lower = Ops::madd(inv, e - g, q);
            const double upper = Ops::madd(inv, e + g, q);
            if (lower == upper) return toggle_sign(lower, x, 0);
        }
    } else {
        const auto& b = rotation_cells[index & 511];
        const auto head = math::add_product<Ops>(b.s.hi, b.c.hi, t);
        const double low = Ops::madd(b.c.hi, r.lo, Ops::madd(b.c.lo, t, b.s.lo));
        const double p = Ops::madd(t, b.c3, -.5*b.s.hi);
        const double q = Ops::madd(t, b.c5, b.c4);
        const double tail = Ops::madd(z*z, b.c6, Ops::madd(z, q, p));
        const double rest = Ops::madd(z, tail, low + head.lo);
        const double lower = head.hi + (rest - native_rotation_guard);
        const double upper = head.hi + (rest + native_rotation_guard);
        if (lower == upper) return toggle_sign(lower, cosine ? 0. : x, index >> 9);
    }
    return circular<Kernel, Ops>(x);
}

// Direct atan avoids the reciprocal reduction for |x| below 15.
// Bin widths double with 1+|x|, bounding the Taylor radius relative
// to the distance to the singularities at +/-i. See accuracy/bounds.py.
inline constexpr double direct_atan_guard = 0x1p-60;

double direct_atan(double x) noexcept {
    const auto a = std::abs(x);
    const auto index = (std::bit_cast<std::uint64_t>(1. + a) >> 46) - (1023u << 6);
    if (index >= 256) return arctangent<Ops>(x);
    const auto& cell = backend::tables::direct_cells[index];
    const double t = a - cell.center, z = t * t;
    const auto p = math::add_product<Ops>(cell.value.hi, cell.slope.hi, t);
    const double extra = Ops::madd(cell.slope.lo, t, cell.value.lo);
    const double tail = Ops::polynomial8(t, z, cell.tail);
    const double rest = Ops::madd(z, tail, extra + p.lo);
    const double lower = p.hi + (rest - direct_atan_guard);
    const double upper = p.hi + (rest + direct_atan_guard);
    if (lower == upper) return copy_sign(lower, x);
    return arctangent<Ops>(x);
}

template<bool Cos>
double short_inverse(double x) noexcept {
    const double a = std::abs(x);
    if (!(a <= short_acos_limit)) {
        if constexpr (Cos) {
            __m128d result;
            if (a < 1 && edge_acos(_mm_set1_pd(x), _mm_set1_pd(a), result))
                return _mm_cvtsd_f64(result);
        }
        return inverse<Ops, Cos>(x);
    }
    if (a < (Cos ? 0x1p-55 : 0x1p-27)) return Cos ? half_pi : x;
    const auto i = cell_index(std::bit_cast<std::uint64_t>(1. - a));
    const auto& cell = backend::tables::asin_cells[i];
    const auto& base = Cos ? backend::tables::acos_values[2 * i + (std::bit_cast<std::uint64_t>(x) >> 63)]
                           : cell.value;
    const double t = a - cell.center;
    const auto p = math::add_product<Ops>(base.hi, cell.slope.hi, t);
    const double low = Ops::madd(cell.slope.lo, t, base.lo);
    const double z = t * t;
    const double tail = Ops::polynomial8(t, z, cell.tail);
    const double rest = Ops::madd(z, tail, low + p.lo);
    const double lower = p.hi + (rest - short_acos_guard);
    const double upper = p.hi + (rest + short_acos_guard);
    if (lower == upper) return Cos ? std::abs(lower) : copy_sign(lower, x);
    // The generic inverse_cell would repeat this exact expansion with
    // x.lo == 0. Reuse its unrounded terms on the shared interval.
    if (a <= 0.9375) {
        const auto v = math::fast_sum(p.hi, rest);
        if (within_limit(v, inverse_limit))
            return Cos ? toggle_sign(v.hi, x, 1) : copy_sign(v.hi, x);
    }
    return inverse_slow<Ops, Cos>(x);
}

double tiny_acos(double x) noexcept {
    return short_inverse<true>(x);
}

// Evaluate the two independent cell polynomials in the same registers.
void tiny_acos_pair(const double* x, double* out) noexcept {
    const auto input = _mm_loadu_pd(x);
    const auto a = _mm_andnot_pd(_mm_set1_pd(-0.), input);
    if (_mm_movemask_pd(_mm_cmple_pd(a, _mm_set1_pd(short_acos_limit))) != 3 ||
        _mm_movemask_pd(_mm_cmplt_pd(a, _mm_set1_pd(0x1p-55)))) {
        __m128d result;
        if (_mm_movemask_pd(_mm_cmpgt_pd(a, _mm_set1_pd(short_acos_limit))) == 3 &&
            _mm_movemask_pd(_mm_cmplt_pd(a, _mm_set1_pd(1.))) == 3 && edge_acos(input, a, result)) {
            _mm_storeu_pd(out, result);
            return;
        }
        out[0] = tiny_acos(x[0]);
        out[1] = tiny_acos(x[1]);
        return;
    }
    const auto q = _mm_castpd_si128(_mm_sub_pd(_mm_set1_pd(1.), a));
    const auto i = cell_index(_mm_cvtsi128_si64(q));
    const auto j = cell_index(_mm_extract_epi64(q, 1));
    const auto& l = backend::tables::asin_cells[i];
    const auto& r = backend::tables::asin_cells[j];
    const auto& v = backend::tables::acos_values[2 * i + (std::bit_cast<std::uint64_t>(x[0]) >> 63)];
    const auto& w = backend::tables::acos_values[2 * j + (std::bit_cast<std::uint64_t>(x[1]) >> 63)];
    const auto t = _mm_sub_pd(a, _mm_set_pd(r.center, l.center));
    const auto slope = _mm_set_pd(r.slope.hi, l.slope.hi);
    const auto base = _mm_set_pd(w.hi, v.hi);
    const auto head = _mm_fmadd_pd(slope, t, base);
    const auto error = _mm_fmadd_pd(slope, t, _mm_sub_pd(base, head));
    const auto low = _mm_fmadd_pd(_mm_set_pd(r.slope.lo, l.slope.lo), t, _mm_set_pd(w.lo, v.lo));
    const auto z = _mm_mul_pd(t, t);
    const auto t4 = _mm256_set_m128d(t, t);
    // Unpacking puts the two inputs in adjacent lanes within each 128-bit half.
    const auto half = [&](int k) {
        const auto c = _mm256_loadu_pd(l.tail + k), d = _mm256_loadu_pd(r.tail + k);
        const auto terms = _mm256_fmadd_pd(t4, _mm256_unpackhi_pd(c, d), _mm256_unpacklo_pd(c, d));
        return _mm_fmadd_pd(z, _mm256_extractf128_pd(terms, 1), _mm256_castpd256_pd128(terms));
    };
    const auto tail = _mm_fmadd_pd(_mm_mul_pd(z, z), half(4), half(0));
    const auto rest = _mm_fmadd_pd(z, tail, _mm_add_pd(error, low));
    const auto margin = _mm_set1_pd(short_acos_guard);
    const auto lower = _mm_add_pd(head, _mm_sub_pd(rest, margin));
    const auto upper = _mm_add_pd(head, _mm_add_pd(rest, margin));
    _mm_storeu_pd(out, _mm_andnot_pd(_mm_set1_pd(-0.), lower));
    const int mask = _mm_movemask_pd(_mm_cmpneq_pd(lower, upper));
    if (mask & 1) out[0] = inverse<Ops, true>(x[0]);
    if (mask & 2) out[1] = inverse<Ops, true>(x[1]);
}
#else
using Ops = backend::math::Portable;
#endif

double native_exp(double x) noexcept { return exponential<backend::Op::exp, Ops>(x); }
double native_exp2(double x) noexcept { return exponential<backend::Op::exp2, Ops>(x); }
double native_expm1(double x) noexcept { return exponential<backend::Op::expm1, Ops>(x); }
double native_log(double x) noexcept { return logarithm<backend::Op::log, Ops>(x); }
double native_log10(double x) noexcept { return logarithm<backend::Op::log10, Ops>(x); }

double native_log2(double x) noexcept { return logarithm<backend::Op::log2, Ops>(x); }
double native_log1p(double x) noexcept { return log_shifted<Ops>(x); }

#ifdef RADIX_HAS_FMA
double native_sin(double x) noexcept { return short_rotation<backend::Op::sin>(x); }
double native_cos(double x) noexcept { return short_rotation<backend::Op::cos>(x); }
double native_tan(double x) noexcept { return short_rotation<backend::Op::tan>(x); }
double native_asin(double x) noexcept { return short_inverse<false>(x); }
double native_acos(double x) noexcept { return short_inverse<true>(x); }
double native_atan(double x) noexcept { return direct_atan(x); }
#else
double native_sin(double x) noexcept { return circular<backend::Op::sin, Ops>(x); }
double native_cos(double x) noexcept { return circular<backend::Op::cos, Ops>(x); }
double native_tan(double x) noexcept { return circular<backend::Op::tan, Ops>(x); }
double native_asin(double x) noexcept { return inverse<Ops, false>(x); }
double native_acos(double x) noexcept { return inverse<Ops, true>(x); }
double native_atan(double x) noexcept { return arctangent<Ops>(x); }
#endif

// First calls through the table and subsequent direct calls use the
// same entry points, even in a build without hardware FMA.
constinit const Functions native{
    native_sin, native_cos, native_tan, native_asin, native_acos, native_atan, angle<Ops>,
    native_exp, native_exp2, native_expm1, native_log, native_log1p, native_log2, native_log10, power<Ops>};

}  // namespace radix::elementary::detail
