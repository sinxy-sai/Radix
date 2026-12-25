#pragma once

#include "backend/operations.hpp"

namespace radix::backend {

namespace avx512 {
std::size_t float_prefix(Op, VectorView<float>, std::span<float>, Unary<float>) noexcept;
}

// Public arrays can resolve special values locally. Generic callers
// must see every exceptional lane through their own fallback.
template<Real T, bool LocalRepair = false>
std::size_t prefix(Op op, VectorView<T> a, VectorView<T> b, std::span<T> out,
                   Unary<T> fallback = nullptr, Binary<T> binary = nullptr) noexcept;

namespace avx2 {
template<Real T>
std::size_t fused_prefix(Op op, VectorView<T> a, VectorView<T> b, std::span<T> out,
                         Unary<T> fallback, Binary<T> binary) noexcept;

// The caller checks FMA3 support and exactly N live elements.
template<int N>
void tiny_log(const float* x, std::span<float> out, Unary<float> fallback);

// The caller checks FMA3 support and 9 <= x.size() <= short_limit.
void short_log(VectorView<float> x, std::span<float> out, Unary<float> fallback);

// The caller checks FMA3 support and x.size() > short_limit.
void array_log(VectorView<float> x, std::span<float> out, Unary<float> fallback);

// The caller checks FMA3 support and 4 <= x.size() <= short_limit.
template<Op Kernel, Real T>
void short_unary(VectorView<T> x, std::span<T> out, Unary<T> fallback);

template<Real T>
std::size_t prefix(Op op, VectorView<T> a, VectorView<T> b, std::span<T> out,
                   Unary<T> fallback, Binary<T> binary) noexcept;
}

}  // namespace radix::backend
