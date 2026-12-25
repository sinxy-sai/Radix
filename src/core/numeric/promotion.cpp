#include <radix/core/precision.hpp>
#include <radix/core/error.hpp>

namespace radix {

DType promote(std::span<const DType> inputs) {
    if (inputs.empty()) throw ShapeError("at least one input type is required");
    bool complex = false, wide = false;
    for (auto type : inputs) {
        switch (type) {
            case DType::boolean: case DType::integer: case DType::float64: wide = true; break;
            case DType::complex128: wide = complex = true; break;
            case DType::complex64: complex = true; break;
            case DType::float16: case DType::float32: break;
            default: throw std::invalid_argument("unknown numeric type");
        }
    }
    if (complex) return wide ? DType::complex128 : DType::complex64;
    return wide ? DType::float64 : DType::float32;
}

}  // namespace radix
