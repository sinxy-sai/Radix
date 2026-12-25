#pragma once

#include <radix/arithmetic/big_int.hpp>
#include <radix/arithmetic/dispatch.hpp>
#include <radix/arithmetic/fixed_point.hpp>
#include <radix/core/buffer.hpp>

#include <cmath>

namespace radix::arithmetic {

// round uses nearest with ties away from zero. fmod takes the sign of x.
template<Real T> [[nodiscard]] inline T abs(T x) noexcept { return std::abs(x); }
template<Real T> [[nodiscard]] Buffer<T> abs(VectorView<T> x);
template<Real T> [[nodiscard]] inline T trunc(T x) noexcept {
    return detail::integral<detail::Direction::trunc>(x);
}
template<Real T> [[nodiscard]] Buffer<T> trunc(VectorView<T> x);
template<Real T> [[nodiscard]] inline T floor(T x) noexcept {
    return detail::integral<detail::Direction::floor>(x);
}
template<Real T> [[nodiscard]] Buffer<T> floor(VectorView<T> x);
template<Real T> [[nodiscard]] inline T ceil(T x) noexcept {
    return detail::integral<detail::Direction::ceil>(x);
}
template<Real T> [[nodiscard]] Buffer<T> ceil(VectorView<T> x);
template<Real T> [[nodiscard]] inline T round(T x) noexcept {
    return detail::integral<detail::Direction::round>(x);
}
template<Real T> [[nodiscard]] Buffer<T> round(VectorView<T> x);

// Binary views must have equal lengths or one input of length one.
template<Real T> [[nodiscard]] inline T add(T x, T y) noexcept { return x + y; }
template<Real T> [[nodiscard]] Buffer<T> add(VectorView<T> x, VectorView<T> y);
template<Real T> [[nodiscard]] inline T subtract(T x, T y) noexcept { return x - y; }
template<Real T> [[nodiscard]] Buffer<T> subtract(VectorView<T> x, VectorView<T> y);
template<Real T> [[nodiscard]] inline T multiply(T x, T y) noexcept { return x * y; }
template<Real T> [[nodiscard]] Buffer<T> multiply(VectorView<T> x, VectorView<T> y);
template<Real T> [[nodiscard]] inline T divide(T x, T y) noexcept { return x / y; }
template<Real T> [[nodiscard]] Buffer<T> divide(VectorView<T> x, VectorView<T> y);
template<Real T> [[nodiscard]] inline T fmod(T x, T y) noexcept {
    if (detail::use_remainder.load(std::memory_order_relaxed)) return detail::native_remainder(x, y);
    return detail::resolve_remainder(x, y);
}
template<Real T> [[nodiscard]] Buffer<T> fmod(VectorView<T> x, VectorView<T> y);

}  // namespace radix::arithmetic
