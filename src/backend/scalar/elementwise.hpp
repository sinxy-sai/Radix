#pragma once

#include <radix/core/buffer.hpp>

namespace radix::backend::scalar {

template<Real T, class Op>
Buffer<T> map(VectorView<T> x, Op op) {
    Buffer<T> out(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) out[i] = op(x[i]);
    return out;
}

template<Real T, class Op>
Buffer<T> map(VectorView<T> x, VectorView<T> y, Op op) {
    if (x.size() == 1) return map(y, [&](T b) { return op(x[0], b); });
    if (y.size() == 1) return map(x, [&](T a) { return op(a, y[0]); });
    if (x.size() != y.size()) throw ShapeError("incompatible elementwise input lengths");
    Buffer<T> out(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) out[i] = op(x[i], y[i]);
    return out;
}

}  // namespace radix::backend::scalar

// Keep instantiations in the library, next to each scalar implementation.
// Public headers only declare ordinary function templates.
#define RADIX_UNARY(name)                                                               \
    template<Real T> Buffer<T> name(VectorView<T> x) {                                 \
        return backend::scalar::map(x, [](T a) { return name<T>(a); });                \
    }                                                                                  \
    template float name(float) noexcept;                                               \
    template double name(double) noexcept;                                             \
    template Buffer<float> name(VectorView<float>);                                    \
    template Buffer<double> name(VectorView<double>)

#define RADIX_BINARY(name)                                                              \
    template<Real T> Buffer<T> name(VectorView<T> x, VectorView<T> y) {                 \
        return backend::scalar::map(x, y, [](T a, T b) { return name<T>(a, b); });      \
    }                                                                                  \
    template float name(float, float) noexcept;                                        \
    template double name(double, double) noexcept;                                     \
    template Buffer<float> name(VectorView<float>, VectorView<float>);                 \
    template Buffer<double> name(VectorView<double>, VectorView<double>)
