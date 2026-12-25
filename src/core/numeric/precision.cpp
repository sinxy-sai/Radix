#include <radix/core/precision.hpp>
#include <stdexcept>

namespace radix {

Precision precision(DType dtype) {
    using F = NumericTraits<float>;
    using D = NumericTraits<double>;
    if (dtype == DType::float32 || dtype == DType::complex64)
        return {dtype, dtype == DType::float32 ? DType::float64 : DType::complex128,
                F::digits, F::needs_product_residual};
    if (dtype == DType::float64 || dtype == DType::complex128)
        return {dtype, dtype == DType::float64 ? DType::float64 : DType::complex128,
                D::digits, D::needs_product_residual};
    throw std::invalid_argument("precision requires a supported storage type");
}

}  // namespace radix
