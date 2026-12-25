#pragma once

#include <functional>
#include <radix/core/buffer.hpp>
#include <radix/core/backend.hpp>
#include "operations.hpp"
#include "core/memory/buffer_access.hpp"
#include "scalar/elementwise.hpp"

namespace radix::backend {

inline std::size_t broadcast_size(std::size_t x, std::size_t y) {
    if (x != y && x != 1 && y != 1) throw ShapeError("incompatible elementwise input lengths");
    return x == 1 ? y : x;
}

// Vector repair may reread a lane after storing a provisional value.
// Only exact aliases can safely run in place, using the scalar loop.
template<Real T>
bool alias(VectorView<T> x, std::span<T> out) {
    if (x.empty() || out.empty()) return false;
    if (x.data() == out.data() && x.size() == out.size()) return true;
    const std::less<const T*> before;
    if (before(x.data(), out.data() + out.size()) && before(out.data(), x.data() + x.size()))
        throw ShapeError("partially overlapping elementwise output");
    return false;
}

template<Op Kernel, auto Prefix, Real T, class Fn>
void write(VectorView<T> x, std::span<T> out, Fn op, bool in_place) {
    std::size_t i = 0;
    if constexpr (Kernel != Op::none) {
        if (!in_place && x.size() >= 2) i = Prefix(Kernel, x, {}, out, +op, nullptr);
    }
    scalar::tail(x, out, i, op);
}

template<Op Kernel, auto Prefix, Real T, class Fn>
void write(VectorView<T> x, VectorView<T> y, std::span<T> out, Fn op, bool in_place) {
    std::size_t i = 0;
    if constexpr (Kernel != Op::none) {
        if (!in_place && out.size() >= 4) i = Prefix(Kernel, x, y, out, nullptr, +op);
    }
    scalar::tail(x, y, out, i, op);
}

template<Op Kernel, auto Prefix, Real T, class Fn>
Buffer<T> map(VectorView<T> x, Fn op) {
    auto out = memory::detail::BufferAccess::output<T>(x.size());
    write<Kernel, Prefix>(x, out.span(), op, false);
    return out;
}

template<Op Kernel, auto Prefix, Real T, class Fn>
Buffer<T> map(VectorView<T> x, VectorView<T> y, Fn op) {
    auto out = memory::detail::BufferAccess::output<T>(broadcast_size(x.size(), y.size()));
    write<Kernel, Prefix>(x, y, out.span(), op, false);
    return out;
}

template<Op Kernel, auto Prefix, Real T, class Fn>
void map_into(VectorView<T> x, std::span<T> out, Fn op) {
    if (x.size() != out.size()) throw ShapeError("incorrect elementwise output length");
    write<Kernel, Prefix>(x, out, op, alias(x, out));
}

template<Op Kernel, auto Prefix, Real T, class Fn>
void map_into(VectorView<T> x, VectorView<T> y, std::span<T> out, Fn op) {
    if (broadcast_size(x.size(), y.size()) != out.size()) throw ShapeError("incorrect elementwise output length");
    const bool ax = alias(x, out), ay = alias(y, out);
    write<Kernel, Prefix>(x, y, out, op, ax || ay);
}

}  // namespace radix::backend

// The explicit operation tag selects a vector prefix for supported functions.
// Keep scalar overloads and the remainder loop in the baseline translation unit.
#define RADIX_UNARY(name) RADIX_UNARY_IMPL(name, none)
#define RADIX_BINARY(name) RADIX_BINARY_IMPL(name, none)
#define RADIX_SIMD_UNARY(name) RADIX_UNARY_IMPL(name, name)
#define RADIX_SIMD_BINARY(name) RADIX_BINARY_IMPL(name, name)

#define RADIX_UNARY_IMPL(name, tag)                                                             \
    template<Real T> Buffer<T> name(VectorView<T> x) {                                          \
        return detail::map<backend::Op::tag>(x, [](T a) { return name<T>(a); });                \
    }                                                                                           \
    template<Real T> void name##_into(VectorView<T> x, std::span<T> out) {                      \
        detail::map_into<backend::Op::tag>(                                                     \
            x, out, [](T a) { return name<T>(a); });                                            \
    }                                                                                           \
    template void name##_into(VectorView<float>, std::span<float>);                             \
    template void name##_into(VectorView<double>, std::span<double>);                           \
    template float name(float) noexcept;                                                        \
    template double name(double) noexcept;                                                      \
    template Buffer<float> name(VectorView<float>);                                             \
    template Buffer<double> name(VectorView<double>)

#define RADIX_BINARY_IMPL(name, tag)                                                            \
    template<Real T> Buffer<T> name(VectorView<T> x, VectorView<T> y) {                         \
        return detail::map<backend::Op::tag>(                                                   \
            x, y, [](T a, T b) { return name<T>(a, b); });                                      \
    }                                                                                           \
    template<Real T> void name##_into(VectorView<T> x, VectorView<T> y, std::span<T> out) {     \
        detail::map_into<backend::Op::tag>(                                                     \
            x, y, out, [](T a, T b) { return name<T>(a, b); });                                 \
    }                                                                                           \
    template void name##_into(VectorView<float>, VectorView<float>, std::span<float>);          \
    template void name##_into(VectorView<double>, VectorView<double>, std::span<double>);       \
    template float name(float, float) noexcept;                                                 \
    template double name(double, double) noexcept;                                              \
    template Buffer<float> name(VectorView<float>, VectorView<float>);                          \
    template Buffer<double> name(VectorView<double>, VectorView<double>)
