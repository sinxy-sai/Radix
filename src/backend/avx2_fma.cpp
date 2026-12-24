#include "fma_ops.hpp"
#include "avx2_math.hpp"

namespace radix::backend::avx2 {

template<Op Kernel, Real T>
RADIX_KERNEL_INLINE void short_group(VectorView<T> x, std::size_t i, T* values, Unary<T> fallback) noexcept {
    const D4 input = load_group<false>(x, i);
    D4 result = 0.;
    unsigned retry;
    if constexpr (Kernel == Op::log) {
        const double* source = nullptr;
        if constexpr (std::same_as<T, double>) source = x.data() + i;
        retry = grid_log<Kernel, math::Fused>(input, result, source);
    } else if constexpr (Kernel == Op::atan) {
        retry = grid_atan<math::Fused>(input, result);
    } else {
        static_assert(Kernel == Op::acos);
        retry = inverse<Kernel, math::Fused>(input, result);
    }
    if constexpr (std::same_as<T, float>)
        _mm_storeu_ps(values + i, _mm256_cvtpd_ps(result.v));
    else
        _mm256_storeu_pd(values + i, result.v);
    if (retry) {
        // The final group overwrites any overlapping lanes. Defer
        // their repairs so an expensive input is never refined twice.
        const auto remaining = x.size() - i - 4;
        if (remaining && remaining < 4) retry &= (1u << remaining) - 1;
        while (retry) {
            const auto j = i + std::countr_zero(retry);
            values[j] = fallback(x[j]);
            retry &= retry - 1;
        }
    }
}

// For 4..32 inputs avoid the general operation switch. Build the result
// on the stack and copy it into its owning buffer in one initialization.
template<Op Kernel, Real T>
Buffer<T> short_unary(VectorView<T> x, Unary<T> fallback) {
    T values[short_limit];
    short_group<Kernel>(x, 0, values, fallback);
    if (x.size() == 4) return Buffer<T>(VectorView<T>(values, 4));
    const auto last = x.size() - 4;
    for (std::size_t i = 4; i < last; i += 4) short_group<Kernel>(x, i, values, fallback);
    short_group<Kernel>(x, last, values, fallback);
    return Buffer<T>(VectorView<T>(values, x.size()));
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
