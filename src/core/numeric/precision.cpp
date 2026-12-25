#include <radix/core/precision.hpp>

namespace radix {
namespace {
template<Real T>
constexpr Precision policy(DType storage) {
    using Traits = NumericTraits<T>;
    using Acc = typename Traits::accumulator_type;
    return {storage, storage >= DType::complex64 ? dtype_of<Complex<Acc>> : dtype_of<Acc>,
            Traits::digits, Traits::needs_product_residual};
}
}

Precision precision(DType dtype) {
    switch (computation_type(dtype, dtype)) {
        case DType::float32: case DType::complex64: return policy<float>(dtype);
        default: return policy<double>(dtype);
    }
}

}  // namespace radix
