#pragma once

#include <algorithm>
#include <functional>
#include <radix/core/buffer.hpp>
#include <radix/core/backend.hpp>
#include "operations.hpp"
#include "core/execution/blocks.hpp"
#include "ranges.hpp"
#include "core/memory/buffer_access.hpp"
#include "scalar/elementwise.hpp"

namespace radix::backend {

// These kernels never reread input memory after a provisional store.
// In particular the remainder family repairs from saved registers.
template<Op Kernel>
inline constexpr bool in_place_safe =
    Kernel == Op::sqrt || Kernel == Op::abs || Kernel == Op::trunc || Kernel == Op::floor || Kernel == Op::ceil ||
    Kernel == Op::round || Kernel == Op::add || Kernel == Op::subtract || Kernel == Op::multiply ||
    Kernel == Op::divide || Kernel == Op::fmod || Kernel == Op::remainder ||
    Kernel == Op::ieee_remainder || Kernel == Op::floor_divide ||
    tensor::info(Kernel).cpu == tensor::CpuGroup::selection;

// Some elementary kernels need the original inputs for late repairs.
// Commit each tile only after the kernel has finished all its reads.
// An exact alias of either operand (including both at once) is legal.
template<auto Prefix, Real T>
std::size_t staged_prefix(Op kernel, VectorView<T> x, VectorView<T> y, std::span<T> out,
                          Unary<T> unary, Binary<T> binary) {
    constexpr std::size_t tile = 2048 / sizeof(T);
    alignas(memory::alignment) T scratch[tile];
    std::size_t pos = 0;
    while (pos < out.size()) {
        const auto n = std::min(tile, out.size() - pos);
        if (n < (binary ? 4u : 2u)) break;
        const auto slice = [&](VectorView<T> a) {
            return a.size() <= 1 ? a : a.subspan(pos, n);
        };
        const auto done = Prefix(kernel, slice(x), slice(y), std::span<T>(scratch, n), unary, binary);
        std::copy_n(scratch, done, out.data() + pos);
        pos += done;
        if (done < n) break;
    }
    return pos;
}

template<Op Kernel, auto Prefix, Real T, class Fn>
void write_block(VectorView<T> x, std::span<T> out, Fn op, bool in_place) {
    std::size_t i = 0;
    if constexpr (Kernel != Op::none) {
        if (x.size() >= 2) {
            if (!in_place || in_place_safe<Kernel>) i = Prefix(Kernel, x, {}, out, +op, nullptr);
            else i = staged_prefix<Prefix, T>(Kernel, x, {}, out, +op, nullptr);
        }
    }
    scalar::tail(x, out, i, op);
}

template<Op Kernel, auto Prefix, Real T, class Fn>
void write_block(VectorView<T> x, VectorView<T> y, std::span<T> out, Fn op, bool in_place) {
    std::size_t i = 0;
    if constexpr (Kernel != Op::none) {
        if (out.size() >= 4) {
            if (!in_place || in_place_safe<Kernel>) i = Prefix(Kernel, x, y, out, nullptr, +op);
            else i = staged_prefix<Prefix, T>(Kernel, x, y, out, nullptr, +op);
        }
    }
    scalar::tail(x, y, out, i, op);
}

template<Op Kernel, auto Prefix, Real T, class Fn, class... Inputs>
void write(std::span<T> out, Fn op, bool in_place, Inputs... inputs) {
    constexpr auto work = [] {
        using enum tensor::CpuGroup;
        if constexpr (Kernel != Op::none) {
            constexpr auto group = tensor::info(Kernel).cpu;
            if constexpr (group == basic || group == rounding || group == selection || group == root)
                return execution::Work::streaming;
        }
        return execution::Work::arithmetic;
    }();
    execution::detail::for_blocks(out.size(), work, [&](auto... spans) {
        write_block<Kernel, Prefix>(spans..., op, in_place);
    }, inputs..., out);
}

template<Op Kernel, auto Prefix, Real T, class Fn>
Buffer<T> map(VectorView<T> x, Fn op) {
    auto out = memory::detail::BufferAccess::output<T>(x.size());
    write<Kernel, Prefix>(out.span(), op, false, x);
    return out;
}

template<Op Kernel, auto Prefix, Real T, class Fn>
Buffer<T> map(VectorView<T> x, VectorView<T> y, Fn op) {
    auto out = memory::detail::BufferAccess::output<T>(broadcast_size(x.size(), y.size()));
    write<Kernel, Prefix>(out.span(), op, false, x, y);
    return out;
}

template<Op Kernel, auto Prefix, Real T, class Fn>
void map_into(VectorView<T> x, std::span<T> out, Fn op) {
    if (x.size() != out.size()) throw ShapeError("incorrect elementwise output length");
    write<Kernel, Prefix>(out, op, alias(x, out), x);
}

template<Op Kernel, auto Prefix, Real T, class Fn>
void map_into(VectorView<T> x, VectorView<T> y, std::span<T> out, Fn op) {
    if (broadcast_size(x.size(), y.size()) != out.size()) throw ShapeError("incorrect elementwise output length");
    const bool ax = alias(x, out), ay = alias(y, out);
    write<Kernel, Prefix>(out, op, ax || ay, x, y);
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
