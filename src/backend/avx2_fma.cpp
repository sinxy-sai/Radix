#include "fma_ops.hpp"
#include "avx2_math.hpp"

#include <algorithm>

namespace radix::backend::avx2 {

// Store four provisional results and return the lanes needing scalar repair.
template<Op Kernel, Real T>
RADIX_KERNEL_INLINE unsigned math_group(VectorView<T> a, std::size_t i, T* out) noexcept {
    using Ops = math::Fused;
    if constexpr (Kernel == Op::log && std::same_as<T, float>) {
        return float_log<Ops>(a.data() + i, out);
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

// The final group can overlap the previous one. A single mask indexed
// by input position prevents duplicate scalar repairs in the overlap.
template<Real T>
RADIX_COLD void repair(VectorView<T> x, T* out, unsigned retry, Unary<T> fallback) noexcept {
    while (retry) {
        const auto j = std::countr_zero(retry);
        out[j] = fallback(x[j]);
        retry &= retry - 1;
    }
}

template<Op Kernel, Real T>
Buffer<T> short_tail(VectorView<T> x, Unary<T> fallback) {
    static_assert(short_limit <= 32);
    T values[short_limit];
    unsigned retry = 0;
    const auto last = x.size() - 4;
    for (std::size_t i = 0; i < last; i += 4)
        retry |= math_group<Kernel>(x, i, values + i) << i;
    retry |= math_group<Kernel>(x, last, values + last) << last;
    Buffer<T> out(VectorView<T>(values, x.size()));
    if (retry) repair(x, out.data(), retry, fallback);
    return out;
}

// For one or two groups there is no loop or intermediate repair branch.
template<Op Kernel, Real T>
Buffer<T> short_unary(VectorView<T> x, Unary<T> fallback) {
    if (x.size() > 8) return short_tail<Kernel>(x, fallback);
    T first[4], end[4];
    unsigned retry = math_group<Kernel>(x, 0, first);
    const auto last = x.size() - 4;
    if (last) retry |= math_group<Kernel>(x, last, end) << last;
    Buffer<T> out(x.size());
    std::copy_n(first, 4, out.data());
    if (last) std::copy_n(end, 4, out.data() + last);
    if (retry) repair(x, out.data(), retry, fallback);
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
