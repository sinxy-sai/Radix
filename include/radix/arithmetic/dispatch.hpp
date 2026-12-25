#pragma once

#include <radix/core/types.hpp>
#include <atomic>

namespace radix::arithmetic::detail {

enum class Direction { trunc, floor, ceil, round };

// Lazy resolution also covers calls from global constructors. True only
// when the corresponding native object and CPU feature are both present.
extern std::atomic<bool> use_rounding;
extern std::atomic<bool> use_remainder;
template<Direction D, Real T> T native_integral(T x) noexcept;
template<Direction D, Real T> T resolve_integral(T x) noexcept;
template<Real T> T native_remainder(T x, T y) noexcept;
template<Real T> T resolve_remainder(T x, T y) noexcept;

template<Direction D, Real T>
inline T integral(T x) noexcept {
    if (use_rounding.load(std::memory_order_relaxed)) return native_integral<D>(x);
    return resolve_integral<D>(x);
}

}  // namespace radix::arithmetic::detail
