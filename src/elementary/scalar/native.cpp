#ifdef RADIX_HAS_FMA
#include "elementary/kernels/fma_ops.hpp"
#include "elementary/tables/phase_table.hpp"
#include "elementary/tables/tangent_table.hpp"
#endif
#include "math.hpp"
#include <array>

namespace radix::elementary::detail {

#ifdef RADIX_HAS_FMA
using Ops = backend::math::Fused;

// Resolved AVX2/FMA calls only. The endpoint test is checked in accuracy/bounds.py.
inline constexpr double short_acos_limit = 0x1.f8p-1;  // 63/64
inline constexpr double short_acos_guard = 0x1p-64;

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

template<bool Cos = true>
bool edge_inverse(__m128d x, __m128d a, __m128d& result) noexcept {
    const auto zero = _mm_setzero_pd();
    const auto z = _mm_mul_pd(_mm_set1_pd(.5), _mm_sub_pd(_mm_set1_pd(1.), a));
    const auto sign = Cos ? _mm_and_pd(x, _mm_set1_pd(-0.)) : _mm_set1_pd(-0.);
    const auto s = _mm_xor_pd(_mm_sqrt_pd(z), sign);
    const auto correction = _mm_div_pd(_mm_fnmadd_pd(s, s, z), s);
    const auto linear = [&](int i) {
        return _mm_fmadd_pd(z, _mm_set1_pd(edge_coeff[i + 1]), _mm_set1_pd(edge_coeff[i]));
    };
    const auto z2 = _mm_mul_pd(z, z);
    const auto p = _mm_fmadd_pd(_mm_mul_pd(z2, z2), _mm_fmadd_pd(z2, linear(6), linear(4)),
                                _mm_fmadd_pd(z2, linear(2), linear(0)));
    // acos(x) starts at 0 or pi, asin(|x|) at pi/2. In each case
    // retain the residual when adding the signed 2*s to that base.
    const auto base = Cos ? _mm_blendv_pd(zero, _mm_set1_pd(pi), x) : _mm_set1_pd(half_pi);
    const auto low = Cos ? _mm_blendv_pd(zero, _mm_set1_pd(2 * math::half_pi_low), x)
                         : _mm_set1_pd(math::half_pi_low);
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

RADIX_KERNEL_INLINE std::pair<double, double> rotation_interval(std::uint64_t index, Pair r) noexcept {
    const double t = r.hi, z = t * t;
    const auto& b = rotation_cells[index & 511];
    const auto head = math::add_product<Ops>(b.s.hi, b.c.hi, t);
    const double low = Ops::madd(b.c.hi, r.lo, Ops::madd(b.c.lo, t, b.s.lo));
    const double p = Ops::madd(t, b.c3, -.5*b.s.hi);
    const double q = Ops::madd(t, b.c5, b.c4);
    const double tail = Ops::madd(z*z, b.c6, Ops::madd(z, q, p));
    const double rest = Ops::madd(z, tail, low + head.lo);
    const double lower = head.hi + (rest - native_rotation_guard);
    const double upper = head.hi + (rest + native_rotation_guard);
    return {lower, upper};
}

template<backend::Op Kernel>
double short_rotation(double x) noexcept {
    constexpr bool cosine = Kernel == backend::Op::cos;
    const double a = std::abs(x);
    std::uint64_t index;
    Pair r;
    if (a < 0x1p20) {
        const double code = Ops::madd(a, 256 * math::two_over_pi, math::rounding_bias);
        index = std::bit_cast<std::uint64_t>(code);
        r = table_remainder<Ops>(a, code - math::rounding_bias);
    } else {
        if (!(a < inf)) return nan_value;
        const auto t = table_fraction(a);
        index = t.index;
        r = math::multiply<Ops>(t.fraction, {half_pi/256, math::half_pi_low/256});
    }
    index += cosine ? 256 : 0;
    if constexpr (Kernel == backend::Op::tan) {
        const double t = r.hi, z = t*t;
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
        const auto [lower, upper] = rotation_interval(index, r);
        if (lower == upper) return toggle_sign(lower, cosine ? 0. : x, index >> 9);
    }
    return circular<Kernel, Ops>(x);
}

// Reject both ends of the table range with one unsigned comparison.
RADIX_KERNEL_INLINE bool in_rotation_grid(double magnitude, double limit) noexcept {
    // Both limits are powers of two, so the high word suffices.
    const auto word = [](double x) { return std::bit_cast<std::uint64_t>(x) >> 32; };
    return word(magnitude) - word(0x1p-7) < word(limit) - word(0x1p-7);
}

// |x| < 2^-7 (atan: |x| < 2^-6). Enclose the nonlinear correction before the last FMA.
// Both endpoints include the rounding of the square and cubic terms.
template<backend::Op Kernel>
RADIX_KERNEL_INLINE double origin_interval(double x) noexcept {
    constexpr bool cosine = Kernel == backend::Op::cos;
    constexpr auto c = short_series<Kernel>();
    constexpr double guard = Kernel == backend::Op::atan ? 0x1p-50 : 0x1p-52;
    const auto t = _mm_set1_pd(x);
    const auto u = _mm_mul_pd(t, t);
    auto p = _mm_set1_pd(c.c2);
    if constexpr (Kernel == backend::Op::tan || Kernel == backend::Op::atan)
        p = _mm_fmadd_pd(u, _mm_set1_pd(c.c3), p);
    p = _mm_fmadd_pd(u, p, _mm_set1_pd(c.c1));
    const auto v = _mm_fmadd_pd(u, p, _mm_set_pd(c.c0 + guard, c.c0 - guard));
    const auto y = _mm_fmadd_pd(cosine ? u : _mm_mul_pd(u, t), v, cosine ? _mm_set1_pd(1.) : t);
    const double first = _mm_cvtsd_f64(y);
    if (first == _mm_cvtsd_f64(_mm_unpackhi_pd(y, y))) return first;
    if constexpr (Kernel == backend::Op::atan) return arctangent<Ops>(x);
    else return circular_slow<Kernel, Ops>(x);
}

// Small phases need only an exact subtraction on the k/64 grid. Outside
// that grid or close to a zero use the pi/512 reduction instead.
inline constexpr double phase_guard = 0x1.cp-49;
inline constexpr double phase_floor = 0x1p-98;

template<backend::Op Kernel>
RADIX_KERNEL_INLINE double phase_rotation(double x) noexcept {
    constexpr bool cosine = Kernel == backend::Op::cos;
    const double a = std::abs(x);
    if (a < origin::direct_limit<Kernel>) return origin::direct<Kernel>(x);
    if (in_rotation_grid(a, 16.)) {
        // The ulp of bias is 1/64 and its low 11 bits are zero.
        constexpr double bias = 0x1.8p46;
        const double code = a + bias;
        const auto& cell = backend::tables::phases[std::bit_cast<std::uint64_t>(code) & 2047];
        const auto t = _mm_set1_pd(a - (code - bias));
        const auto z = _mm_mul_pd(t, t);
        const auto s = std::bit_cast<__m128d>(cell.sine);
        const auto c = std::bit_cast<__m128d>(cell.cosine);
        const auto sign = _mm_set1_pd(-0.);
        const auto base = cosine ? c : s, slope = cosine ? _mm_xor_pd(s, sign) : c;
        // The acceptance test requires |base| >= 2|slope*t|. Sterbenz
        // makes base - pair exact there, leaving just the FMA residual.
        const auto pair = _mm_fmadd_pd(slope, t, base);
        const auto error = _mm_fmadd_sd(slope, t, _mm_sub_sd(base, pair));
        const auto low = _mm_add_sd(_mm_unpackhi_pd(pair, pair), error);

        // Compute both tails in parallel and round each product before
        // the last FMA. Their errors are attenuated by t^2.
        const auto high = _mm_fmadd_pd(z, _mm_set_pd(-1./5040, -1./720), _mm_set_pd(1./120, 1./24));
        const auto poly = _mm_fmadd_pd(z, high, _mm_set_pd(-1./6, -0.5));
        const auto w = _mm_mul_pd(_mm_unpacklo_pd(base, slope), poly);
        const auto tail = _mm_fmadd_sd(t, _mm_unpackhi_pd(w, w), w);
        const auto rest = _mm_fmadd_sd(z, tail, low);
        const auto margin = _mm_fmadd_pd(z, _mm_set_pd(phase_guard, -phase_guard),
                                         _mm_set_pd(phase_floor, -phase_floor));
        const auto bounds = _mm_add_pd(_mm_movedup_pd(pair), _mm_add_pd(_mm_movedup_pd(rest), margin));
        if (std::abs(_mm_cvtsd_f64(base)) >= 0x1p-6 &&
            _mm_cvtsd_f64(bounds) >= _mm_cvtsd_f64(_mm_unpackhi_pd(bounds, bounds))) {
            if constexpr (cosine) return _mm_cvtsd_f64(bounds);
            return _mm_cvtsd_f64(_mm_xor_pd(bounds, _mm_and_pd(_mm_set1_pd(x), sign)));
        }
    } else if (a < 0x1p-7) return origin_interval<Kernel>(x);
    return short_rotation<Kernel>(x);
}

// On a half-step pi/1024 grid the Taylor interval stays far from
// every pole except the last few cells. Reflect at the half turn so
// tan and its derivatives need only one positive quarter-turn table.
template <bool Fixed>
RADIX_KERNEL_INLINE double tangent_grid(double x, double a) noexcept {
    std::uint64_t code;
    Pair r;
    if constexpr (!Fixed) {
        const double value = Ops::madd(a, 512 * math::two_over_pi, math::rounding_bias);
        code = std::bit_cast<std::uint64_t>(value);
        r = table_remainder<Ops>(a, (value - math::rounding_bias)*.5);
    } else {
        const auto t = table_fraction<true>(a);
        code = t.index;
        r = math::multiply<Ops>(t.fraction, {half_pi/512, math::half_pi_low/512});
    }
    const int k = int((code + 512) & 1023) - 512;
    const unsigned index = unsigned(std::abs(k)) - 2;
    if (index < std::size(backend::tables::tangent_cells)) {
        const auto& cell = backend::tables::tangent_cells[index];
        const double t = toggle_sign(r.hi, 0., k < 0), z=t*t;
        const auto head = Ops::linear(cell.value, cell.slope, t);
        const auto low = Ops::madd(cell.slope.hi, toggle_sign(r.lo,0.,k < 0), head.lo);
        const auto rest = Ops::madd(z, Ops::polynomial8(t,z,cell.tail), low);
        const auto lower = head.hi + (rest - cell.guard);
        const auto upper = head.hi + (rest + cell.guard);
        if (lower == upper) return toggle_sign(lower, x, k < 0);
    }
    return short_rotation<backend::Op::tan>(x);
}

// Keep the fixed-point products out of the register allocation for small angles.
RADIX_COLD double far_tangent(double x) noexcept {
    return tangent_grid<true>(x, std::abs(x));
}

RADIX_KERNEL_INLINE double direct_tan(double x) noexcept {
    const double a = std::abs(x);
    if (a < origin::direct_limit<backend::Op::tan>) return origin::direct<backend::Op::tan>(x);
    if (in_rotation_grid(a, 0x1p20)) return tangent_grid<false>(x, a);
    if (a < 0x1p-7) return origin_interval<backend::Op::tan>(x);
    return a < inf ? far_tangent(x) : nan_value;
}

// Evaluate both endpoints with the same correction. Each guard
// bounds this cell, including the nonlinear rounding and its tail.
RADIX_KERNEL_INLINE bool direct_series(double a, const backend::tables::SeriesCell& c, double& out) noexcept {
    const double t = a - c.center, z = t * t;
    const auto p = Ops::linear(c.value, c.slope, t);
    const auto rest = Ops::madd(z, Ops::polynomial8(t, z, c.tail), p.lo);
    out = p.hi + (rest - c.guard);
    return out >= p.hi + (rest + c.guard);
}

// Direct atan avoids the reciprocal reduction for |x| below 15.
// Bin widths double with 1+|x|, bounding the Taylor radius relative
// to the distance to the singularities at +/-i. See accuracy/bounds.py.
double direct_atan(double x) noexcept {
    const auto a = std::abs(x);
    if (a < origin::direct_limit<backend::Op::atan>) return origin::direct<backend::Op::atan>(x);
    const auto index = (std::bit_cast<std::uint64_t>(1. + a) >> 46) - (1023u << 6);
    // Keep cells 1..255 on the table path. Cell zero implies |x| < 1/64.
    if (index - 1 >= 255) {
        if (!index) return origin_interval<backend::Op::atan>(x);
        return arctangent<Ops>(x);
    }
    double v;
    if (direct_series(a, backend::tables::direct_cells[index], v))
        return Ops::signed_magnitude(v, x);
    return arctangent<Ops>(x);
}

inline constexpr double short_angle_guard = 0x1.8p-63;

double short_angle(double y, double x) noexcept {
    // Restrict the quotient and its FMA correction to normal numbers.
    // Extreme scales and all axes retain the full atan2 rules.
    const auto regular = [](double a) {
        constexpr auto lower = std::uint64_t{1023 - 500} << 52;
        constexpr auto upper = std::uint64_t{1023 + 500} << 52;
        return std::bit_cast<std::uint64_t>(a) - lower < upper - lower;
    };
    const double a = std::abs(y), b = std::abs(x);
    if (!regular(a) || !regular(b)) return angle<Ops>(y, x);
    // Division by a positive power of two is exact. Both inputs are
    // regular, so the quotient stays normal even at the range limits.
    const auto exponent = std::bit_cast<std::uint64_t>(x);
    if (!(exponent & 0x800fffffffffffffull)) {
        const auto bits = std::bit_cast<std::uint64_t>(y) + std::bit_cast<std::uint64_t>(1.) - exponent;
        return direct_atan(std::bit_cast<double>(bits));
    }
    const double n = Ops::minimum(a,b), d = Ops::maximum(a,b);
    if (n <= d * 0x1p-56) return angle<Ops>(y, x);
    const double inv = 1. / d, q = n * inv;
    const auto index = static_cast<unsigned>(q * 128.);
    const auto phase = 2 * (std::bit_cast<std::uint64_t>(x) >> 63) + (a > b);
    const double error = Ops::madd(-q, d, n) * inv;
    const auto& cell = backend::tables::atan_cells[index];
    const auto base = backend::tables::atan_values[4*index + phase];
    const double t = q - cell.center, u = t + error, z = u * u;
    const auto p = Ops::linear(base, cell.slope, t);
    const double low = Ops::madd(cell.slope.hi, error, p.lo);
    const double rest = Ops::madd(z, Ops::polynomial8(u, z, cell.tail), low);
    const double margin = std::abs(p.hi) * short_angle_guard;
    const double lower = p.hi + (rest - margin);
    const double upper = p.hi + (rest + margin);
    if (lower >= upper) return Ops::signed_magnitude(std::abs(lower), y);
    return angle<Ops>(y, x);
}

template<bool Cos>
RADIX_COLD double inverse_edge(double x, double a) noexcept {
    __m128d result;
    if (a < 1 && edge_inverse<Cos>(_mm_set1_pd(x), _mm_set1_pd(a), result)) {
        const double v = _mm_cvtsd_f64(result);
        return Cos ? v : copy_sign(v, x);
    }
    return inverse<Ops, Cos>(x);
}

struct alignas(64) AcosCell {
    double center{}, guard{};
    Pair slope{}, bases[2]{};
    backend::tables::SeriesTail tail{};
};
constexpr auto acos_cells = [] {
    using namespace backend::tables;
    std::array<AcosCell, std::size(asin_cells)> out{};
    for (std::size_t i=0;i<out.size();++i) {
        const auto& c = asin_cells[i];
        out[i] = {c.center, c.guard, c.slope, {acos_values[2*i], acos_values[2*i+1]}, c.tail};
    }
    return out;
}();

template<bool Cos>
RADIX_COLD double inverse_exception(std::uint64_t word) noexcept {
    const double x = std::bit_cast<double>(word);
    const auto a = std::abs(x);
    if (!(a <= short_acos_limit)) return inverse_edge<Cos>(x, a);
    return inverse_slow<Ops,Cos>(x);
}

template<bool Cos>
RADIX_KERNEL_INLINE double short_inverse(double x) noexcept {
    constexpr unsigned minimum = std::bit_cast<std::uint64_t>(origin::direct_limit<Cos ? backend::Op::acos : backend::Op::asin>) >> 32;
    constexpr unsigned maximum = std::bit_cast<std::uint64_t>(short_acos_limit) >> 32;
    const auto word = std::bit_cast<std::uint64_t>(x);
    const auto magnitude = static_cast<unsigned>(word >> 32) & 0x7fffffffu;
    if (magnitude - minimum >= maximum - minimum) {
        if (magnitude < minimum) return origin::direct<Cos ? backend::Op::acos : backend::Op::asin>(x);
        return inverse_exception<Cos>(word);
    }
    const double a = std::abs(x);
    const auto i = cell_index(std::bit_cast<std::uint64_t>(1. - a));
    if constexpr (Cos) {
        const auto& cell = acos_cells[i];
        const auto& base = cell.bases[word >> 63];
        const double t = a - cell.center, z = t*t;
        const auto p = Ops::linear(base, cell.slope, t);
        const double tail = Ops::polynomial8(t, z, cell.tail);
        const double lower = p.hi + Ops::madd(z, tail, p.lo - cell.guard);
        const double upper = p.hi + Ops::madd(z, tail, p.lo + cell.guard);
        if (lower >= upper) return std::abs(lower);
    } else {
        double v;
        if (direct_series(a, backend::tables::asin_cells[i], v))
            return toggle_sign(v, x, 0);
    }
    return inverse_exception<Cos>(word);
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
            _mm_movemask_pd(_mm_cmplt_pd(a, _mm_set1_pd(1.))) == 3 && edge_inverse(input, a, result)) {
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
    const auto half = [&](bool upper) {
        const auto pairs = [&](const double* a, const double* b) {
            const auto c = _mm256_load_pd(a), d = _mm256_load_pd(b);
            return upper ? _mm256_unpackhi_pd(c, d) : _mm256_unpacklo_pd(c, d);
        };
        const auto terms = _mm256_fmadd_pd(t4, pairs(l.tail.odd, r.tail.odd), pairs(l.tail.even, r.tail.even));
        return _mm_fmadd_pd(z, _mm256_extractf128_pd(terms, 1), _mm256_castpd256_pd128(terms));
    };
    const auto tail = _mm_fmadd_pd(_mm_mul_pd(z, z), half(true), half(false));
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
double native_sin(double x) noexcept { return phase_rotation<backend::Op::sin>(x); }
double native_cos(double x) noexcept { return phase_rotation<backend::Op::cos>(x); }
double native_tan(double x) noexcept { return direct_tan(x); }
double native_asin(double x) noexcept { return short_inverse<false>(x); }
double native_acos(double x) noexcept { return short_inverse<true>(x); }
double native_atan(double x) noexcept { return direct_atan(x); }
double native_atan2(double y, double x) noexcept { return short_angle(y, x); }
#else
double native_sin(double x) noexcept { return circular<backend::Op::sin, Ops>(x); }
double native_cos(double x) noexcept { return circular<backend::Op::cos, Ops>(x); }
double native_tan(double x) noexcept { return circular<backend::Op::tan, Ops>(x); }
double native_asin(double x) noexcept { return inverse<Ops, false>(x); }
double native_acos(double x) noexcept { return inverse<Ops, true>(x); }
double native_atan(double x) noexcept { return arctangent<Ops>(x); }
double native_atan2(double y, double x) noexcept { return angle<Ops>(y, x); }
#endif

std::pair<double, double> native_sincos(double x) noexcept {
#ifdef RADIX_HAS_FMA
    const double a = std::abs(x);
    if (a >= 0x1p-7 && a <= 4096.) {
        const double code = Ops::madd(a, 256 * math::two_over_pi, math::rounding_bias);
        const auto index = std::bit_cast<std::uint64_t>(code);
        const auto r = table_remainder<Ops>(a, code - math::rounding_bias);
        const auto s = rotation_interval(index, r);
        const auto c = rotation_interval(index + 256, r);
        return {s.first == s.second ? toggle_sign(s.first, x, index >> 9) : circular<backend::Op::sin, Ops>(x),
                c.first == c.second ? toggle_sign(c.first, 0., (index + 256) >> 9) : circular<backend::Op::cos, Ops>(x)};
    }
#endif
    return {circular<backend::Op::sin, Ops>(x), circular<backend::Op::cos, Ops>(x)};
}

// First calls through the table and subsequent direct calls use the
// same entry points, even in a build without hardware FMA.
constinit const Functions native{
    native_sin, native_cos, native_tan, native_asin, native_acos, native_atan, native_atan2,
    native_exp, native_exp2, native_expm1, native_log, native_log1p, native_log2, native_log10, power<Ops>};

}  // namespace radix::elementary::detail
