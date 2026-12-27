#include "prefix.hpp"
#include <radix/core/backend.hpp>

namespace radix::backend::avx2 {

template<Real T>
std::size_t prefix(Op op, VectorView<T> a, VectorView<T> b, std::span<T> out,
                   Unary<T> fallback, Binary<T> binary) noexcept {
    if (op == Op::sqrt) {
        constexpr auto lanes = 32 / sizeof(T);
        const auto end = out.size() / lanes * lanes;
        for (std::size_t i = 0; i < end; i += lanes) {
            if constexpr (std::same_as<T, float>)
                _mm256_storeu_ps(out.data() + i, _mm256_sqrt_ps(_mm256_loadu_ps(a.data() + i)));
            else
                _mm256_storeu_pd(out.data() + i, _mm256_sqrt_pd(_mm256_loadu_pd(a.data() + i)));
        }
        return end;
    }
    return elementary_prefix<math::Portable>(op, a, b, out, fallback, binary);
}

template std::size_t prefix(Op, VectorView<float>, VectorView<float>, std::span<float>,
                            Unary<float>, Binary<float>) noexcept;
template std::size_t prefix(Op, VectorView<double>, VectorView<double>, std::span<double>,
                            Unary<double>, Binary<double>) noexcept;

template<Real T>
std::size_t sincos_prefix(VectorView<T> x, std::span<T> sine, std::span<T> cosine,
                          Unary<T> sin_fn, Unary<T> cos_fn) noexcept {
    return paired_sincos<math::Portable>(x, sine, cosine, sin_fn, cos_fn);
}

template std::size_t sincos_prefix(VectorView<float>, std::span<float>, std::span<float>,
                                    Unary<float>, Unary<float>) noexcept;
template std::size_t sincos_prefix(VectorView<double>, std::span<double>, std::span<double>,
                                    Unary<double>, Unary<double>) noexcept;

}  // namespace radix::backend::avx2
