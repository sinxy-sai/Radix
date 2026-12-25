#pragma once

#include <radix/core/traits.hpp>
#include <cstddef>
#include <span>

namespace radix {

enum class DType { boolean, integer, float16, float32, float64, complex64, complex128 };
struct Precision {
    DType storage, accumulator;
    unsigned digits;
    bool needs_product_residual;
};

// Input normalization for real kernels. An integer or Python float
// promotes the computation to FP64, even in the presence of FP32.
[[nodiscard]] DType promote(std::span<const DType> inputs);
[[nodiscard]] Precision precision(DType dtype);
void convert(VectorView<float> input, std::span<double> output);
void convert(VectorView<double> input, std::span<float> output);

}  // namespace radix
