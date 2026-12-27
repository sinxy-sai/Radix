#pragma once

#include "ranges.hpp"
#include "core/memory/buffer_access.hpp"
#include <radix/core/execution.hpp>

namespace radix::backend {

template <ComplexScalar T, Scalar U> void check_complex(VectorView<T> x, std::span<U> out) {
    if (x.size() != out.size()) throw ShapeError("incorrect elementwise output length");
    if constexpr (std::same_as<T, U>) {
        alias(x, out);
    } else if (memory::overlaps(x, out)) {
        throw ShapeError("component output overlaps input");
    }
}

template <ComplexScalar T> void check_complex(VectorView<T> a, VectorView<T> b, std::span<T> out) {
    if (broadcast_size(a.size(), b.size()) != out.size())
        throw ShapeError("incorrect elementwise output length");
    alias(a, out);
    alias(b, out);
}

// Output regions are disjoint. A length-one input is only read and
// cannot alias a longer destination, including in a parallel kernel.
template <class Fn> void complex_blocks(std::size_t n, std::size_t grain, const Fn& work) {
    if (n < 2 * grain || execution::thread_limit() == 1) {
        if (n) work(0, n);
        return;
    }
    execution::parallel_for((n - 1) / grain + 1, n / grain, [&](std::size_t i) {
        const auto first = grain * i;
        work(first, std::min(n - first, grain));
    });
}

} // namespace radix::backend

// Public vector overloads reuse the checked preallocated implementation.
#define RADIX_COMPLEX_UNARY_IMPL(name, C)                                                                    \
    template C name<C>(C) noexcept;                                                                          \
    template Buffer<C> name(VectorView<C>);                                                                  \
    template void name##_into(VectorView<C>, std::span<C>)

#define RADIX_COMPLEX_UNARY(name)                                                                            \
    template <ComplexScalar T> Buffer<T> name(VectorView<T> x) {                                             \
        auto result = memory::detail::BufferAccess::output<T>(x.size());                                     \
        name##_into<T>(x, result.span());                                                                    \
        return result;                                                                                       \
    }                                                                                                        \
    RADIX_COMPLEX_UNARY_IMPL(name, Complex<float>);                                                          \
    RADIX_COMPLEX_UNARY_IMPL(name, Complex<double>)

#define RADIX_COMPLEX_BINARY_IMPL(name, C)                                                                   \
    template C name<C>(C, C) noexcept;                                                                       \
    template Buffer<C> name(VectorView<C>, VectorView<C>);                                                   \
    template void name##_into(VectorView<C>, VectorView<C>, std::span<C>)

#define RADIX_COMPLEX_BINARY(name)                                                                           \
    template <ComplexScalar T> Buffer<T> name(VectorView<T> x, VectorView<T> y) {                            \
        auto result = memory::detail::BufferAccess::output<T>(backend::broadcast_size(x.size(), y.size()));  \
        name##_into<T>(x, y, result.span());                                                                 \
        return result;                                                                                       \
    }                                                                                                        \
    RADIX_COMPLEX_BINARY_IMPL(name, Complex<float>);                                                         \
    RADIX_COMPLEX_BINARY_IMPL(name, Complex<double>)

#define RADIX_COMPONENT_IMPL(name, R)                                                                        \
    template R name<Complex<R>>(Complex<R>) noexcept;                                                        \
    template Buffer<R> name(VectorView<Complex<R>>);                                                         \
    template void name##_into(VectorView<Complex<R>>, std::span<R>)

#define RADIX_COMPONENT(name)                                                                                \
    template <ComplexScalar T> Buffer<typename T::value_type> name(VectorView<T> x) {                        \
        auto result = memory::detail::BufferAccess::output<typename T::value_type>(x.size());                \
        name##_into<T>(x, result.span());                                                                    \
        return result;                                                                                       \
    }                                                                                                        \
    RADIX_COMPONENT_IMPL(name, float);                                                                       \
    RADIX_COMPONENT_IMPL(name, double)
