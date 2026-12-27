#include <radix/arithmetic.hpp>
#include "core/backend/elementwise.hpp"
#include "kernels/dispatch.hpp"
#if defined(RADIX_HAS_SVE) || defined(RADIX_HAS_NEON)
#include "core/backend/simd/arm.hpp"
#endif

namespace radix::arithmetic {
namespace detail {

template <Real T>
std::size_t prefix(backend::Op op, VectorView<T> a, VectorView<T> b, std::span<T> out, backend::Unary<T>,
                   backend::Binary<T>) noexcept {
#if defined(RADIX_HAS_SVE) || defined(RADIX_HAS_NEON)
    const auto path = backend::select(op, sizeof(T) * 8, out.size());
#ifdef RADIX_HAS_SVE
    if (path == backend::Kernel::sve) return backend::arm::sve<T>(op, a, b, {}, out);
#endif
#ifdef RADIX_HAS_NEON
    if (path == backend::Kernel::neon) return backend::arm::neon<T>(op, a, b, {}, out);
#endif
#elif defined(RADIX_HAS_AVX2)
    const auto path = backend::select(op, sizeof(T) * 8, out.size(), a.size() == 1 || b.size() == 1);
#ifdef RADIX_HAS_FMA
    if (path == backend::Kernel::avx2_fma) return backend::avx2::remainder_prefix(op, a, b, out);
#endif
#ifdef RADIX_HAS_AVX512
    if (path == backend::Kernel::avx512) {
        if (tensor::info(op).cpu == tensor::CpuGroup::remainder)
            return backend::avx512::remainder_prefix(op, a, b, out);
        return backend::avx512::arithmetic_prefix(op, a, b, out);
    }
#endif
    if (path == backend::Kernel::avx2) return backend::avx2::arithmetic_prefix(op, a, b, out);
#else
    (void)op;
    (void)a;
    (void)b;
    (void)out;
#endif
    return 0;
}

template <backend::Op Kernel, Real T, class... Args> Buffer<T> map(VectorView<T> x, Args... args) {
    return backend::map<Kernel, prefix<T>>(x, args...);
}

template <backend::Op Kernel, Real T, class... Args> void map_into(VectorView<T> x, Args... args) {
    backend::map_into<Kernel, prefix<T>>(x, args...);
}

} // namespace detail

RADIX_SIMD_UNARY(abs);
RADIX_SIMD_UNARY(trunc);
RADIX_SIMD_UNARY(floor);
RADIX_SIMD_UNARY(ceil);
RADIX_SIMD_UNARY(round);
RADIX_SIMD_BINARY(add);
RADIX_SIMD_BINARY(subtract);
RADIX_SIMD_BINARY(multiply);
RADIX_SIMD_BINARY(divide);
RADIX_SIMD_BINARY(fmod);
RADIX_SIMD_UNARY(negate);
RADIX_SIMD_UNARY(rint);
RADIX_SIMD_BINARY(copysign);
RADIX_SIMD_BINARY(minimum);
RADIX_SIMD_BINARY(maximum);
RADIX_SIMD_BINARY(fmin);
RADIX_SIMD_BINARY(fmax);
RADIX_SIMD_BINARY(nextafter);
RADIX_SIMD_BINARY(ieee_remainder);
RADIX_SIMD_BINARY(floor_divide);
RADIX_SIMD_BINARY(remainder);

template <Real T>
static void divmod_block(VectorView<T> x, VectorView<T> y, std::span<T> quotient, std::span<T> remainder) {
    const auto n = quotient.size();
    std::size_t i = 0;
#ifdef RADIX_HAS_FMA
    const auto path =
        backend::select(backend::Op::floor_divide, sizeof(T) * 8, n, x.size() == 1 || y.size() == 1);
#ifdef RADIX_HAS_AVX512
    if (path == backend::Kernel::avx512)
        i = backend::avx512::remainder_prefix(backend::Op::floor_divide, x, y, quotient, remainder);
#endif
    if (path == backend::Kernel::avx2_fma)
        i = backend::avx2::remainder_prefix(backend::Op::floor_divide, x, y, quotient, remainder);
#endif
    for (; i < n; ++i) {
        const auto [q, r] = divmod<T>(x[x.size() == 1 ? 0 : i], y[y.size() == 1 ? 0 : i]);
        quotient[i] = q;
        remainder[i] = r;
    }
}

template <Real T>
void divmod_into(VectorView<T> x, VectorView<T> y, std::span<T> quotient, std::span<T> remainder) {
    const auto n = backend::broadcast_size(x.size(), y.size());
    if (quotient.size() != n || remainder.size() != n) throw ShapeError("incorrect divmod output length");
    if (memory::overlaps(quotient, remainder)) throw ShapeError("divmod outputs overlap");
    backend::alias(x, quotient);
    backend::alias(x, remainder);
    backend::alias(y, quotient);
    backend::alias(y, remainder);
    execution::detail::for_blocks(n, execution::Work::arithmetic, divmod_block<T>, x, y, quotient, remainder);
}

template <Real T> std::pair<Buffer<T>, Buffer<T>> divmod(VectorView<T> x, VectorView<T> y) {
    const auto n = backend::broadcast_size(x.size(), y.size());
    auto q = memory::detail::BufferAccess::output<T>(n);
    auto r = memory::detail::BufferAccess::output<T>(n);
    divmod_into(x, y, q.span(), r.span());
    return {std::move(q), std::move(r)};
}

template void divmod_into(VectorView<float>, VectorView<float>, std::span<float>, std::span<float>);
template void divmod_into(VectorView<double>, VectorView<double>, std::span<double>, std::span<double>);
template std::pair<Buffer<float>, Buffer<float>> divmod(VectorView<float>, VectorView<float>);
template std::pair<Buffer<double>, Buffer<double>> divmod(VectorView<double>, VectorView<double>);

namespace {
using backend::Op;

template <Op op, Real T>
void ternary_block(VectorView<T> x, VectorView<T> y, VectorView<T> z, std::span<T> out) {
    const auto n = out.size();
    std::size_t i = 0;
    [[maybe_unused]] const auto path =
        backend::select(op, sizeof(T) * 8, n, x.size() == 1 || y.size() == 1 || z.size() == 1);
#ifdef RADIX_HAS_AVX512
    if (path == backend::Kernel::avx512) i = backend::avx512::ternary_prefix(op, x, y, z, out);
#endif
#ifdef RADIX_HAS_SVE
    if (path == backend::Kernel::sve) i = backend::arm::sve(op, x, y, z, out);
#endif
#ifdef RADIX_HAS_NEON
    if (path == backend::Kernel::neon) i = backend::arm::neon(op, x, y, z, out);
#endif
#ifdef RADIX_HAS_AVX2
    if (path == backend::Kernel::avx2) {
        if constexpr (op == Op::multiply_add) i = backend::avx2::multiply_add_prefix(x, y, z, out);
        if constexpr (op == Op::clip) i = backend::avx2::clip_prefix(x, y, z, out);
    }
#endif
#ifdef RADIX_HAS_FMA
    if constexpr (op == Op::fma)
        if (path == backend::Kernel::avx2_fma) i = backend::avx2::fma_prefix(x, y, z, out);
#endif
    for (; i < n; ++i) {
        const T a = x[x.size() == 1 ? 0 : i], b = y[y.size() == 1 ? 0 : i], c = z[z.size() == 1 ? 0 : i];
        if constexpr (op == Op::multiply_add) out[i] = a * b + c; // contraction disabled
        if constexpr (op == Op::clip) out[i] = arithmetic::clip(a, b, c);
        if constexpr (op == Op::fma) out[i] = arithmetic::fma(a, b, c);
    }
}

template <Op op, Real T> void ternary(VectorView<T> x, VectorView<T> y, VectorView<T> z, std::span<T> out) {
    const auto n = backend::broadcast_size(backend::broadcast_size(x.size(), y.size()), z.size());
    if (out.size() != n) throw ShapeError("incorrect elementwise output length");
    backend::alias(x, out);
    backend::alias(y, out);
    backend::alias(z, out);
    execution::detail::for_blocks(n, execution::Work::streaming, ternary_block<op, T>, x, y, z, out);
}
} // namespace

#define RADIX_TERNARY(name)                                                                                  \
    template <Real T>                                                                                        \
    void name##_into(VectorView<T> x, VectorView<T> y, VectorView<T> z, std::span<T> out) {                  \
        ternary<Op::name>(x, y, z, out);                                                                     \
    }                                                                                                        \
    template <Real T> Buffer<T> name(VectorView<T> x, VectorView<T> y, VectorView<T> z) {                    \
        const auto n = backend::broadcast_size(backend::broadcast_size(x.size(), y.size()), z.size());       \
        auto out = memory::detail::BufferAccess::output<T>(n);                                               \
        ternary<Op::name>(x, y, z, out.span());                                                              \
        return out;                                                                                          \
    }                                                                                                        \
    template Buffer<float> name(VectorView<float>, VectorView<float>, VectorView<float>);                    \
    template Buffer<double> name(VectorView<double>, VectorView<double>, VectorView<double>);                \
    template void name##_into(VectorView<float>, VectorView<float>, VectorView<float>, std::span<float>);    \
    template void name##_into(VectorView<double>, VectorView<double>, VectorView<double>, std::span<double>)
RADIX_TERNARY(multiply_add);
RADIX_TERNARY(fma);
RADIX_TERNARY(clip);
#undef RADIX_TERNARY

} // namespace radix::arithmetic
