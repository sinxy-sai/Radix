#include "fma_ops.hpp"
#include "avx2_math.hpp"

namespace radix::backend::avx2 {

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
