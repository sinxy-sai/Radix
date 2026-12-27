#include "dispatch.hpp"
#include "core/backend/simd/real256.hpp"
#include "ternary.hpp"

namespace radix::backend::avx2 {

template <Real T>
std::size_t fma_prefix(VectorView<T> x, VectorView<T> y, VectorView<T> z, std::span<T> out) noexcept {
    return simd::ternary_prefix<RealLanes<T>>(x, y, z, out, [](auto a, auto b, auto c) {
        if constexpr (std::same_as<T, float>)
            return _mm256_fmadd_ps(a, b, c);
        else
            return _mm256_fmadd_pd(a, b, c);
    });
}

template std::size_t fma_prefix(VectorView<float>, VectorView<float>, VectorView<float>,
                                std::span<float>) noexcept;
template std::size_t fma_prefix(VectorView<double>, VectorView<double>, VectorView<double>,
                                std::span<double>) noexcept;

} // namespace radix::backend::avx2
