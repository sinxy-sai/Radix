#pragma once

#include <radix/core/buffer.hpp>
#include <radix/core/types.hpp>

namespace radix::memory::detail {

// Only for kernels that overwrite all lanes before exposing the result.
// Start the lifetime of the real elements without zeroing their storage.
struct BufferAccess {
    template<Real T>
    static Buffer<T> output(std::size_t n) {
        return Buffer<T>(n, typename Buffer<T>::ForOverwrite{});
    }
};

}  // namespace radix::memory::detail

namespace radix::backend {

enum class Op { none, abs, trunc, floor, ceil, round, add, subtract, multiply, divide,
                sqrt, exp, exp2, expm1, log, log2, log10, log1p, pow,
                sin, cos, tan, asin, acos, atan, atan2 };

template<Real T> using Unary = T (*)(T);
template<Real T> using Binary = T (*)(T, T);

// Process complete register groups, returning the first index left for scalar code.
template<Real T>
std::size_t prefix(Op op, VectorView<T> a, VectorView<T> b, std::span<T> out,
                   Unary<T> fallback = nullptr, Binary<T> binary = nullptr) noexcept;

namespace avx2 {
inline constexpr std::size_t short_limit = 32;

// The caller checks FMA3 support and exactly N live elements.
template<int N>
Buffer<float> tiny_log(const float* x, Unary<float> fallback);

// The caller checks FMA3 support and 9 <= x.size() <= short_limit.
Buffer<float> short_log(VectorView<float> x, Unary<float> fallback);

// The caller checks FMA3 support and x.size() > short_limit.
Buffer<float> array_log(VectorView<float> x, Unary<float> fallback);

// The caller checks FMA3 support and 4 <= x.size() <= short_limit.
template<Op Kernel, Real T>
Buffer<T> short_unary(VectorView<T> x, Unary<T> fallback);

template<Real T>
std::size_t prefix(Op op, VectorView<T> a, VectorView<T> b, std::span<T> out,
                   Unary<T> fallback, Binary<T> binary) noexcept;
}

}  // namespace radix::backend
