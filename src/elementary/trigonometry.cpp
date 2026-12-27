#include <radix/elementary.hpp>
#include <radix/core/backend.hpp>
#include "elementwise.hpp"

namespace radix::elementary {

RADIX_SIMD_UNARY(sin);
RADIX_SIMD_UNARY(cos);
RADIX_SIMD_UNARY(tan);
RADIX_SIMD_UNARY(asin);
RADIX_SIMD_UNARY(acos);
RADIX_SIMD_UNARY(atan);
RADIX_SIMD_BINARY(atan2);

namespace {
template<Real T>
void sincos_block(VectorView<T> x, std::span<T> sine, std::span<T> cosine) {
    std::size_t i = 0;
#ifdef RADIX_HAS_AVX2
    {
        const auto path = backend::select(backend::Op::sin, sizeof(T) * 8, x.size());
#ifdef RADIX_HAS_AVX512
        if constexpr (std::same_as<T, float>)
            if (path == backend::Kernel::avx512)
                i = backend::avx512::sincos_prefix(x, sine, cosine, sin<T>, cos<T>);
#endif
#ifdef RADIX_HAS_FMA
        if (path == backend::Kernel::avx2_fma)
            i = backend::avx2::fused_sincos_prefix<T>(x, sine, cosine, sin<T>, cos<T>);
#endif
        if (path == backend::Kernel::avx2)
            i = backend::avx2::sincos_prefix<T>(x, sine, cosine, sin<T>, cos<T>);
    }
#endif
    for (; i < x.size(); ++i) {
        const auto pair = sincos<T>(x[i]);
        sine[i] = pair.first;
        cosine[i] = pair.second;
    }
}

template<Real T>
void staged_sincos(VectorView<T> x, std::span<T> sine, std::span<T> cosine) {
    // Preserve the input of the aliased output through lane repair.
    constexpr std::size_t tile = 2048 / sizeof(T);
    alignas(memory::alignment) T original[tile];
    for (std::size_t i = 0; i < x.size(); i += tile) {
        const auto n = std::min(tile, x.size() - i);
        std::copy_n(x.data() + i, n, original);
        sincos_block<T>({original, n}, sine.subspan(i, n), cosine.subspan(i, n));
    }
}

} // namespace

template<Real T>
void sincos_into(VectorView<T> x, std::span<T> sine, std::span<T> cosine) {
    if (x.size() != sine.size() || x.size() != cosine.size())
        throw ShapeError("incorrect sincos output length");
    if (memory::overlaps(sine, cosine)) throw ShapeError("sincos outputs overlap");
    const bool alias_sin = backend::alias(x, sine), alias_cos = backend::alias(x, cosine);
    execution::detail::for_blocks(x.size(), execution::Work::arithmetic,
        (alias_sin || alias_cos) ? staged_sincos<T> : sincos_block<T>, x, sine, cosine);
}

template<Real T>
std::pair<Buffer<T>, Buffer<T>> sincos(VectorView<T> x) {
    auto sine = memory::detail::BufferAccess::output<T>(x.size());
    auto cosine = memory::detail::BufferAccess::output<T>(x.size());
    sincos_into(x, sine.span(), cosine.span());
    return {std::move(sine), std::move(cosine)};
}

template void sincos_into(VectorView<float>, std::span<float>, std::span<float>);
template void sincos_into(VectorView<double>, std::span<double>, std::span<double>);
template std::pair<Buffer<float>, Buffer<float>> sincos(VectorView<float>);
template std::pair<Buffer<double>, Buffer<double>> sincos(VectorView<double>);

}  // namespace radix::elementary
