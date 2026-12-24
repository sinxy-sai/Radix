#pragma once

#include <radix/core/buffer.hpp>
#include <radix/core/backend.hpp>
#include "backend/dispatch.hpp"

namespace radix::backend::scalar {

template<Op Kernel, Real T, class Fn>
Buffer<T> map(VectorView<T> x, Fn op) {
#ifdef RADIX_HAS_FMA
    if constexpr ((Kernel == Op::log && std::same_as<T, double>) || Kernel == Op::acos || Kernel == Op::atan) {
        if (x.size() >= 4 && x.size() <= avx2::short_limit && fma_enabled())
            return avx2::short_unary<Kernel>(x, +op);
    }
#endif
    auto out = memory::detail::BufferAccess::output<T>(x.size());
    std::size_t i = 0;
    if constexpr (Kernel != Op::none) {
        if (x.size() >= 32 / sizeof(T)) i = prefix<T>(Kernel, x, {}, out.span(), +op);
    }
    for (; i < out.size(); ++i) out[i] = op(x[i]);
    return out;
}

template<Op Kernel, Real T, class Fn>
Buffer<T> map(VectorView<T> x, VectorView<T> y, Fn op) {
    if (x.size() != y.size() && x.size() != 1 && y.size() != 1)
        throw ShapeError("incompatible elementwise input lengths");
    auto out = memory::detail::BufferAccess::output<T>(x.size() == 1 ? y.size() : x.size());
    std::size_t i = 0;
    if constexpr (Kernel != Op::none) {
        if (out.size() >= 32 / sizeof(T)) i = prefix<T>(Kernel, x, y, out.span(), nullptr, +op);
    }
    if (x.size() == 1) {
        for (; i < out.size(); ++i) out[i] = op(x[0], y[i]);
    } else if (y.size() == 1) {
        for (; i < out.size(); ++i) out[i] = op(x[i], y[0]);
    } else {
        for (; i < out.size(); ++i) out[i] = op(x[i], y[i]);
    }
    return out;
}

}  // namespace radix::backend::scalar

// The explicit operation tag selects a vector prefix for supported functions.
// Keep scalar overloads and the remainder loop in the baseline translation unit.
#define RADIX_UNARY(name) RADIX_UNARY_IMPL(name, none)
#define RADIX_BINARY(name) RADIX_BINARY_IMPL(name, none)
#define RADIX_SIMD_UNARY(name) RADIX_UNARY_IMPL(name, name)
#define RADIX_SIMD_BINARY(name) RADIX_BINARY_IMPL(name, name)

#define RADIX_UNARY_IMPL(name, tag)                                                     \
    template<Real T> Buffer<T> name(VectorView<T> x) {                                  \
        return backend::scalar::map<backend::Op::tag>(x, [](T a) { return name<T>(a); }); \
    }                                                                                   \
    template float name(float) noexcept;                                                \
    template double name(double) noexcept;                                              \
    template Buffer<float> name(VectorView<float>);                                     \
    template Buffer<double> name(VectorView<double>)

#define RADIX_BINARY_IMPL(name, tag)                                                    \
    template<Real T> Buffer<T> name(VectorView<T> x, VectorView<T> y) {                  \
        return backend::scalar::map<backend::Op::tag>(                                  \
            x, y, [](T a, T b) { return name<T>(a, b); });                              \
    }                                                                                   \
    template float name(float, float) noexcept;                                         \
    template double name(double, double) noexcept;                                      \
    template Buffer<float> name(VectorView<float>, VectorView<float>);                  \
    template Buffer<double> name(VectorView<double>, VectorView<double>)
