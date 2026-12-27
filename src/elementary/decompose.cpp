#include <radix/arithmetic.hpp>
#include <radix/elementary.hpp>
#include "elementwise.hpp"

namespace radix::elementary {

template <Real T>
static void ldexp_block(VectorView<T> x, VectorView<std::int32_t> exponent, std::span<T> out) {
    const auto n = out.size();
    std::size_t i = 0;
#ifdef RADIX_HAS_AVX2
    if (backend::select(backend::Op::ldexp, sizeof(T) * 8, n) == backend::Kernel::avx2)
        i = backend::avx2::ldexp_prefix(x, exponent, out);
#endif
    for (; i < n; ++i)
        out[i] = elementary::ldexp(x[x.size() == 1 ? 0 : i], exponent[exponent.size() == 1 ? 0 : i]);
}

template <Real T> void ldexp_into(VectorView<T> x, VectorView<std::int32_t> exponent, std::span<T> out) {
    const auto n = backend::broadcast_size(x.size(), exponent.size());
    if (out.size() != n) throw ShapeError("incorrect ldexp output length");
    if (memory::overlaps(exponent, out)) throw ShapeError("ldexp exponent overlaps output");
    backend::alias(x, out);
    execution::detail::for_blocks(n, execution::Work::streaming, ldexp_block<T>, x, exponent, out);
}

template <Real T> Buffer<T> ldexp(VectorView<T> x, VectorView<std::int32_t> exponent) {
    auto out = memory::detail::BufferAccess::output<T>(backend::broadcast_size(x.size(), exponent.size()));
    ldexp_into(x, exponent, out.span());
    return out;
}

template <Real T> std::pair<T, T> modf(T x) noexcept {
    const T integral = arithmetic::trunc(x);
    const T fractional = x == integral ? std::copysign(T{}, x) : x - integral;
    return {fractional, integral};
}

template <Real T>
static void frexp_block(VectorView<T> x, std::span<T> fraction, std::span<std::int32_t> exponent) {
    std::size_t i = 0;
#ifdef RADIX_HAS_AVX2
    if (execution::current_context().simd != execution::Simd::scalar && backend::avx2_enabled())
        i = backend::avx2::frexp_prefix(x, fraction, exponent);
#endif
    for (; i < x.size(); ++i) {
        const auto [m, e] = frexp(x[i]);
        fraction[i] = m;
        exponent[i] = e;
    }
}

template <Real T> void frexp_into(VectorView<T> x, std::span<T> fraction, std::span<std::int32_t> exponent) {
    if (x.size() != fraction.size() || x.size() != exponent.size())
        throw ShapeError("incorrect frexp output length");
    if (memory::overlaps(fraction, exponent) || memory::overlaps(x, exponent))
        throw ShapeError("frexp exponent storage overlaps real data");
    backend::alias(x, fraction);
    execution::detail::for_blocks(x.size(), execution::Work::streaming, frexp_block<T>, x, fraction,
                                  exponent);
}

template <Real T> static void modf_block(VectorView<T> x, std::span<T> fraction, std::span<T> integral) {
    std::size_t i = 0;
#ifdef RADIX_HAS_AVX2
    if (execution::current_context().simd != execution::Simd::scalar && backend::avx2_enabled())
        i = backend::avx2::modf_prefix(x, fraction, integral);
#endif
    for (; i < x.size(); ++i) {
        const auto [f, t] = modf(x[i]);
        fraction[i] = f;
        integral[i] = t;
    }
}

template <Real T> void modf_into(VectorView<T> x, std::span<T> fraction, std::span<T> integral) {
    if (x.size() != fraction.size() || x.size() != integral.size())
        throw ShapeError("incorrect modf output length");
    if (memory::overlaps(fraction, integral)) throw ShapeError("modf outputs overlap");
    backend::alias(x, fraction);
    backend::alias(x, integral);
    execution::detail::for_blocks(x.size(), execution::Work::streaming, modf_block<T>, x, fraction, integral);
}

template <Real T> std::pair<Buffer<T>, Buffer<T>> modf(VectorView<T> x) {
    auto f = memory::detail::BufferAccess::output<T>(x.size());
    auto t = memory::detail::BufferAccess::output<T>(x.size());
    modf_into(x, f.span(), t.span());
    return {std::move(f), std::move(t)};
}

template <Real T> std::pair<Buffer<T>, Buffer<std::int32_t>> frexp(VectorView<T> x) {
    auto f = memory::detail::BufferAccess::output<T>(x.size());
    auto e = memory::detail::BufferAccess::output<std::int32_t>(x.size());
    frexp_into(x, f.span(), e.span());
    return {std::move(f), std::move(e)};
}

template std::pair<float, float> modf(float) noexcept;
template void ldexp_into(VectorView<float>, VectorView<std::int32_t>, std::span<float>);
template void ldexp_into(VectorView<double>, VectorView<std::int32_t>, std::span<double>);
template Buffer<float> ldexp(VectorView<float>, VectorView<std::int32_t>);
template Buffer<double> ldexp(VectorView<double>, VectorView<std::int32_t>);
template std::pair<double, double> modf(double) noexcept;
template void modf_into(VectorView<float>, std::span<float>, std::span<float>);
template void modf_into(VectorView<double>, std::span<double>, std::span<double>);
template void frexp_into(VectorView<float>, std::span<float>, std::span<std::int32_t>);
template void frexp_into(VectorView<double>, std::span<double>, std::span<std::int32_t>);
template std::pair<Buffer<float>, Buffer<float>> modf(VectorView<float>);
template std::pair<Buffer<double>, Buffer<double>> modf(VectorView<double>);
template std::pair<Buffer<float>, Buffer<std::int32_t>> frexp(VectorView<float>);
template std::pair<Buffer<double>, Buffer<std::int32_t>> frexp(VectorView<double>);

} // namespace radix::elementary
