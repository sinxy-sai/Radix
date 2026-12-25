#pragma once

#include "backend/operations.hpp"

namespace radix::backend {

namespace avx512 {
std::size_t float_prefix(Op, VectorView<float>, std::span<float>, Unary<float>) noexcept;
}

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
