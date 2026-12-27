#pragma once

#include <radix/core/types.hpp>
#include "core/compiler.hpp"

#include <cstdint>

namespace radix::backend::simd {

// A store a few bytes ahead of the next source load can look dependent
// until the CPU has the full addresses. This also occurs on disjoint pages.
// When both directions are legal, prefer one without that short distance.
// The decision affects scheduling only. Actual overlap is validated at entry.
template <class T>
inline bool reverse_stream(std::span<T> dst, VectorView<T> a, VectorView<T> b, VectorView<T> c) noexcept {
    if (dst.size_bytes() < 16384) return false;
    const auto distance = [&](VectorView<T> x) {
        if (x.size() != dst.size()) return std::uintptr_t{};
        return (reinterpret_cast<std::uintptr_t>(dst.data()) - reinterpret_cast<std::uintptr_t>(x.data())) &
               std::uintptr_t{4095};
    };
    const auto x = distance(a), y = distance(b), z = distance(c);
    if (x > 4096 - 320 || y > 4096 - 320 || z > 4096 - 320) return false;
    return (x && x < 320) || (y && y < 320) || (z && z < 320);
}

template <std::size_t Lanes, class Fn>
RADIX_KERNEL_INLINE void forward_groups(std::size_t end, const Fn& group) noexcept {
    std::size_t i = 0;
    for (; end - i >= 4 * Lanes; i += 4 * Lanes) {
        group(i);
        group(i + Lanes);
        group(i + 2 * Lanes);
        group(i + 3 * Lanes);
    }
    for (; i < end; i += Lanes) group(i);
}

template <std::size_t Lanes, class T, class Fn>
RADIX_KERNEL_INLINE void stream_groups(std::size_t end, std::span<T> dst, VectorView<T> x, VectorView<T> y,
                                       const Fn& group, VectorView<T> z = {}) noexcept {
    if (reverse_stream(dst, x, y, z)) {
        while (end >= 4 * Lanes) {
            group(end - Lanes);
            group(end - 2 * Lanes);
            group(end - 3 * Lanes);
            group(end - 4 * Lanes);
            end -= 4 * Lanes;
        }
        while (end) {
            end -= Lanes;
            group(end);
        }
        return;
    }
    forward_groups<Lanes>(end, group);
}

} // namespace radix::backend::simd
