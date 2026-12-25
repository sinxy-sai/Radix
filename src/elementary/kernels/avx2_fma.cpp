#include "core/buffer_access.hpp"
#include "fma_ops.hpp"
#include "avx2_math.hpp"
#include <radix/core/constants.hpp>

namespace radix::backend::avx2 {

// For a binary32 result, a binary64 enclosure suffices for most lanes.
// Reuse the acos half-angle reduction and the same degree-18 polynomial.
// The floor avoids subnormal powers for tiny x. See accuracy/bounds.py.
inline constexpr double float_acos_guard = 0x1p-41;
inline constexpr double float_acos_floor = 0x1p-52;

RADIX_KERNEL_INLINE unsigned float_acos(D4 x, float* out) noexcept {
    using Ops = math::Fused;
    // Zero out invalid lanes so that adjacent values can still use the polynomial.
    D4 a = magnitude(x);
    const auto valid = _mm256_cmp_pd(a.v, _mm256_set1_pd(1.), _CMP_LT_OQ);
    const unsigned invalid = _mm256_movemask_pd(valid) ^ 15;
    if (invalid) {
        x = _mm256_and_pd(valid, x.v);
        a = _mm256_and_pd(valid, a.v);
    }
    const auto small = _mm256_cmp_pd(a.v, _mm256_set1_pd(.5), _CMP_LE_OQ);
    const D4 t = (1. - a)*.5;
    const D4 square = _mm256_max_pd((x*x).v, _mm256_set1_pd(float_acos_floor));
    const D4 z = select(small, square, t);
    const D4 tail = math::polynomial<Ops>(tables::asin_tail, z);
    const D4 lead = Ops::madd(z, Ops::madd(z, D4{3./40}, D4{1./6}), D4{1.});
    const D4 p = Ops::madd(z*z*z, tail, lead);
    const D4 root = _mm256_xor_pd(_mm256_sqrt_pd(t.v), _mm256_andnot_pd(x.v, _mm256_set1_pd(-0.)));
    const D4 y = select(small, x, root+root);
    const D4 base = select(small, math::half_pi, select(x.v, 2.*math::half_pi, 0.));
    const D4 v = Ops::difference(base, y, p);
    const auto lower = _mm256_cvtpd_ps((v * (1. - float_acos_guard)).v);
    const auto upper = _mm256_cvtpd_ps((v * (1. + float_acos_guard)).v);
    _mm_storeu_ps(out, lower);
    return (_mm_movemask_ps(_mm_cmpeq_ps(lower, upper)) ^ 15) | invalid;
}

// Store four provisional results and return the lanes needing scalar repair.
template<Op Kernel, Real T>
RADIX_KERNEL_INLINE unsigned math_group(VectorView<T> a, std::size_t i, T* out) noexcept {
    using Ops = math::Fused;
    if constexpr (Kernel == Op::acos && std::same_as<T, float>) {
        return float_acos(load_group<false>(a, i), out);
    } else {
        const auto x = load_group<false>(a, i);
        D4 result = 0.;
        unsigned retry;
        if constexpr (Kernel == Op::log) retry = grid_log<Kernel, Ops>(x, result, a.data() + i);
        else if constexpr (Kernel == Op::acos) retry = fused_acos<Ops>(x, result);
        else {
            static_assert(Kernel == Op::atan);
            retry = grid_atan<Ops>(x, result);
        }
        if constexpr (std::same_as<T, float>) {
            _mm_storeu_ps(out, _mm256_cvtpd_ps(result.v));
        } else {
            _mm256_storeu_pd(out, result.v);
        }
        return retry;
    }
}

// Two adjacent logarithms fit in one XMM register. Use the same
// binary64 polynomial and endpoint check without duplicating lanes.
struct LogPair {
    __m128d v;
    LogPair(__m128d x) noexcept : v(x) {}
    LogPair(double x) noexcept : v(_mm_set1_pd(x)) {}
    friend LogPair operator+(LogPair a, LogPair b) noexcept { return _mm_add_pd(a.v, b.v); }
    friend LogPair operator*(LogPair a, LogPair b) noexcept { return _mm_mul_pd(a.v, b.v); }
    static LogPair madd(LogPair a, LogPair b, LogPair c) noexcept {
        return _mm_fmadd_pd(a.v, b.v, c.v);
    }
};

RADIX_KERNEL_INLINE unsigned store_log_pair(LogPair y, float* out, double guard = float_log_guard) noexcept {
    const auto lower = _mm_cvtpd_ps((y * (1. - guard)).v);
    const auto upper = _mm_cvtpd_ps((y * (1. + guard)).v);
    return store_float_log<2>(lower, _mm_cmpeq_ps(lower, upper), out);
}

RADIX_KERNEL_INLINE unsigned float_log_pair(const float* x, float* out) noexcept {
    const auto bits = _mm_loadu_si64(x);
    if (near_one<2>(bits)) {
        const auto d = _mm_sub_ps(_mm_castsi128_ps(bits), _mm_set1_ps(1.f));
        return store_log_pair(float_log_value<LogPair, LogPair>(_mm_cvtps_pd(d), 0., 0.), out, float_log_direct_guard);
    }
    const auto valid = positive_normals(bits);
    if (_mm_movemask_ps(_mm_castsi128_ps(valid)) != 3)
        return mixed_float_log<math::Fused, 2>(bits, valid, out);
    const auto frac = _mm_and_si128(bits, _mm_set1_epi32(0x7fffff));
    const auto scaled = _mm_or_si128(frac, _mm_set1_epi32((127 - 10) << 23));
    const auto m = _mm_cvtps_pd(_mm_castsi128_ps(scaled));
    const auto k = _mm_cvtepi32_pd(_mm_sub_epi32(_mm_srli_epi32(bits, 23), _mm_set1_epi32(127)));
    const auto cell = [](float a) {
        return _mm_load_pd(grid::log_words.data() + ((std::bit_cast<unsigned>(a) >> 12) & 2046u));
    };
    const auto a = cell(x[0]), b = cell(x[1]);
    const auto head = _mm_unpacklo_pd(a, b);
    const auto j = _mm_andnot_pd(_mm_castsi128_pd(_mm_set1_epi64x(grid::log_mask)), head);
    const auto base = _mm_fmadd_pd(k, _mm_set1_pd(grid::high), _mm_sub_pd(head, j));
    const auto tail = _mm_fmadd_pd(k, _mm_set1_pd(grid::low), _mm_unpackhi_pd(a, b));
    const auto r = _mm_fmsub_pd(m, j, _mm_set1_pd(1.));
    return store_log_pair(float_log_value<LogPair, LogPair>(r, base, tail), out);
}

// A single remaining binary32 log needs only one table lookup. Use
// the same reduction, binary64 polynomial and endpoint test as a full group.
RADIX_KERNEL_INLINE unsigned float_log_tail(float x, float* out) noexcept {
    using Ops = math::Fused;
    unsigned bits = std::bit_cast<unsigned>(x);
    int exponent = static_cast<int>(bits >> 23) - 127;
    if (bits - 0x00800000u >= 0x7f000000u) {
        if (bits == 0 || bits >= 0x00800000u) return 1;
        // Shift the highest stored fraction bit to the implicit leading one.
        const int shift = std::countl_zero(bits) - 8;
        bits <<= shift;
        exponent = -126 - shift;
    }
    const double k = exponent;
    const double m = std::bit_cast<float>((bits & 0x7fffffu) | ((127 - 10) << 23));
    const auto* cell = grid::log_words.data() + ((bits >> 12) & 2046u);
    const double j = Ops::clear_bits(cell[0], grid::log_mask);
    const double r = Ops::madd(m, j, -1.);
    const double base = Ops::madd(k, grid::high, cell[0] - j);
    const double tail = Ops::madd(k, grid::low, cell[1]);
    const double y = float_log_value<Ops>(r, base, tail);
    *out = static_cast<float>(y * (1. - float_log_guard));
    return *out != static_cast<float>(y * (1. + float_log_guard));
}

// The final group can overlap the previous one. A single mask indexed
// by input position prevents duplicate scalar repairs in the overlap.
template<Op Kernel, Real T>
RADIX_COLD void repair(VectorView<T> x, T* out, unsigned retry, Unary<T> fallback) noexcept {
    while (retry) {
        const auto j = std::countr_zero(retry);
        retry &= retry - 1;
        if constexpr (Kernel == Op::log) {
            // A pole or domain error needs no scalar range reduction.
            if (x[j] <= 0) {
                out[j] = x[j] == 0 ? -constants::infinity<T> : constants::quiet_nan<T>;
                continue;
            }
        }
        if constexpr (Kernel == Op::acos) {
            if (x[j] == 1 || x[j] == -1) {
                out[j] = x[j] == 1 ? T{0} : constants::pi<T>;
                continue;
            }
            if (std::abs(x[j]) > 1) {
                out[j] = constants::quiet_nan<T>;
                continue;
            }
        }
        out[j] = fallback(x[j]);
    }
}

// Specialize up to two groups. No dynamic loop bounds
// or overlapping writes are needed for these sizes.
template<int N>
Buffer<float> tiny_log(const float* x, Unary<float> fallback) {
    auto out = memory::detail::BufferAccess::output<float>(N);
    static_assert(N >= 2 && N <= 8);
    unsigned retry;
    if constexpr (N == 2) retry = float_log_pair(x, out.data());
    else retry = float_log<math::Fused, (N == 3 ? 3 : 4), true, (N <= 5)>(x, out.data());
    if constexpr (N == 5) retry |= float_log_tail(x[4], out.data() + 4) << 4;
    if constexpr (N == 6) retry |= float_log_pair(x + 4, out.data() + 4) << 4;
    if constexpr (N == 7) retry |= float_log<math::Fused, 3, true, false>(x + 4, out.data() + 4) << 4;
    if constexpr (N == 8) retry |= float_log<math::Fused, 4, true, false>(x + 4, out.data() + 4) << 4;
    if (retry) repair<Op::log, float>({x, N}, out.data(), retry, fallback);
    return out;
}
template Buffer<float> tiny_log<2>(const float*, Unary<float>);
template Buffer<float> tiny_log<3>(const float*, Unary<float>);
template Buffer<float> tiny_log<4>(const float*, Unary<float>);
template Buffer<float> tiny_log<5>(const float*, Unary<float>);
template Buffer<float> tiny_log<6>(const float*, Unary<float>);
template Buffer<float> tiny_log<7>(const float*, Unary<float>);
template Buffer<float> tiny_log<8>(const float*, Unary<float>);

RADIX_KERNEL_INLINE unsigned log_remainder(const float* in, float* dst, std::size_t n) noexcept {
    switch (n) {
        case 1: return float_log_tail(*in, dst);
        case 2: return float_log_pair(in, dst);
        case 3: return float_log<math::Fused, 3, true, false>(in, dst);
        default: return 0;
    }
}

// For up to 32 elements a single mask can defer all scalar work.
Buffer<float> short_log(VectorView<float> x, Unary<float> fallback) {
    static_assert(short_limit <= 32);
    auto out = memory::detail::BufferAccess::output<float>(x.size());
    const auto end = x.size() / 4 * 4;
    unsigned retry = 0;
    for (std::size_t i = 0; i < end; i += 4)
        retry |= float_log<math::Fused, 4, true>(x.data() + i, out.data() + i) << i;
    if (x.size() != end)
        retry |= log_remainder(x.data() + end, out.data() + end, x.size() - end) << end;
    if (retry) repair<Op::log, float>(x, out.data(), retry, fallback);
    return out;
}

// Avoid a second dispatch and never evaluate a tail element twice.
Buffer<float> array_log(VectorView<float> x, Unary<float> fallback) {
    auto out = memory::detail::BufferAccess::output<float>(x.size());
    const auto end = x.size() / 4 * 4;
    // Keep near-one runs cheap. After the first mixed group the table
    // is valid for every remaining normal input, including those near one.
    std::size_t i = 0;
    for (; i < end; i += 4) {
        const auto bits = _mm_castps_si128(_mm_loadu_ps(x.data() + i));
        if (!near_one(bits)) break;
        const auto retry = direct_float_log<math::Fused, 4>(_mm_castsi128_ps(bits), out.data() + i);
        if (retry) repair<Op::log, float>({x.data() + i, 4}, out.data() + i, retry, fallback);
    }
    for (; i < end; i += 4) {
        const auto retry = float_log<math::Fused, 4, true, false>(x.data() + i, out.data() + i);
        if (retry) repair<Op::log, float>({x.data() + i, 4}, out.data() + i, retry, fallback);
    }
    const auto* in = x.data() + end;
    auto* dst = out.data() + end;
    const auto retry = log_remainder(in, dst, x.size() - end);
    if (retry) repair<Op::log, float>({in, x.size() - end}, dst, retry, fallback);
    return out;
}

// The last complete load can overlap the previous group. Direct stores
// and the final repair pass together cover every output lane.
template<Op Kernel, Real T>
Buffer<T> short_unary(VectorView<T> x, Unary<T> fallback) {
    static_assert(short_limit <= 32);
    auto out = memory::detail::BufferAccess::output<T>(x.size());
    const auto last = x.size() - 4;
    unsigned retry = math_group<Kernel>(x, 0, out.data());
    for (std::size_t i = 4; i < last; i += 4)
        retry |= math_group<Kernel>(x, i, out.data() + i) << i;
    if (last) retry |= math_group<Kernel>(x, last, out.data() + last) << last;
    if (retry) repair<Kernel>(x, out.data(), retry, fallback);
    return out;
}
template Buffer<double> short_unary<Op::log>(VectorView<double>, Unary<double>);
template Buffer<float> short_unary<Op::acos>(VectorView<float>, Unary<float>);
template Buffer<double> short_unary<Op::acos>(VectorView<double>, Unary<double>);
template Buffer<float> short_unary<Op::atan>(VectorView<float>, Unary<float>);
template Buffer<double> short_unary<Op::atan>(VectorView<double>, Unary<double>);

template<Real T>
std::size_t fused_prefix(Op op, VectorView<T> a, VectorView<T> b, std::span<T> out,
                         Unary<T> fallback, Binary<T> binary) noexcept {
    return elementary_prefix<math::Fused>(op, a, b, out, fallback, binary);
}

template std::size_t fused_prefix(Op, VectorView<float>, VectorView<float>, std::span<float>,
                                  Unary<float>, Binary<float>) noexcept;
template std::size_t fused_prefix(Op, VectorView<double>, VectorView<double>, std::span<double>,
                                  Unary<double>, Binary<double>) noexcept;

}  // namespace radix::backend::avx2
