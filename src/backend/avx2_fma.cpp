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
    const D4 a = magnitude(x);
    if (!all(_mm256_cmp_pd(a.v, _mm256_set1_pd(1.), _CMP_LT_OQ))) return 15;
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
    return _mm_movemask_ps(_mm_cmpeq_ps(lower, upper)) ^ 15;
}

// Store four provisional results and return the lanes needing scalar repair.
template<Op Kernel, Real T>
RADIX_KERNEL_INLINE unsigned math_group(VectorView<T> a, std::size_t i, T* out) noexcept {
    using Ops = math::Fused;
    if constexpr (Kernel == Op::log && std::same_as<T, float>) {
        return float_log<Ops>(a.data() + i, out);
    } else if constexpr (Kernel == Op::acos && std::same_as<T, float>) {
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

// A single remaining binary32 log needs only one table lookup. Use
// the same reduction, binary64 polynomial and endpoint test as a full group.
RADIX_KERNEL_INLINE unsigned float_log_tail(float x, float* out) noexcept {
    using Ops = math::Fused;
    const unsigned bits = std::bit_cast<unsigned>(x);
    if (bits - 0x00800000u >= 0x7f000000u) return 1;
    const double k = static_cast<int>(bits >> 23) - 127;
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
        out[j] = fallback(x[j]);
    }
}

// Specialize up to one full group plus one tail. No dynamic loop bounds
// or overlapping writes are needed for these sizes.
template<int N>
Buffer<float> tiny_log(const float* x, Unary<float> fallback) {
    auto out = memory::detail::BufferAccess::output<float>(N);
    static_assert(N >= 2 && N <= 5);
    unsigned retry = float_log<math::Fused, (N < 4 ? N : 4)>(x, out.data());
    if constexpr (N == 5) retry |= float_log_tail(x[4], out.data() + 4) << 4;
    if (retry) repair<Op::log, float>({x, N}, out.data(), retry, fallback);
    return out;
}
template Buffer<float> tiny_log<2>(const float*, Unary<float>);
template Buffer<float> tiny_log<3>(const float*, Unary<float>);
template Buffer<float> tiny_log<4>(const float*, Unary<float>);
template Buffer<float> tiny_log<5>(const float*, Unary<float>);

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
    if (last) {
        if constexpr (Kernel == Op::log && std::same_as<T, float>) {
            if (last % 4 == 1)
                retry |= float_log_tail(x[last + 3], out.data() + last + 3) << (last + 3);
            else
                retry |= math_group<Kernel>(x, last, out.data() + last) << last;
        } else {
            retry |= math_group<Kernel>(x, last, out.data() + last) << last;
        }
    }
    if (retry) repair<Kernel>(x, out.data(), retry, fallback);
    return out;
}

template Buffer<float> short_unary<Op::log>(VectorView<float>, Unary<float>);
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
