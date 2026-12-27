#pragma once

#include <radix/core/buffer.hpp>
#include <radix/core/traits.hpp>

namespace radix::arithmetic {

template <Scalar T> [[nodiscard]] constexpr bool isfinite(T x) noexcept {
    if constexpr (Real<T>)
        return radix::detail::is_finite(x);
    else
        return arithmetic::isfinite(x.real()) && arithmetic::isfinite(x.imag());
}
template <Scalar T> [[nodiscard]] constexpr bool isinf(T x) noexcept {
    if constexpr (Real<T>)
        return radix::detail::magnitude_bits(x) == radix::detail::infinity_bits<T>;
    else
        return arithmetic::isinf(x.real()) || arithmetic::isinf(x.imag());
}
template <Scalar T> [[nodiscard]] constexpr bool isnan(T x) noexcept {
    if constexpr (Real<T>)
        return radix::detail::magnitude_bits(x) > radix::detail::infinity_bits<T>;
    else
        return arithmetic::isnan(x.real()) || arithmetic::isnan(x.imag());
}
template <Real T> [[nodiscard]] constexpr bool signbit(T x) noexcept {
    return radix::detail::sign_bits(x) != 0;
}

template <Scalar T> [[nodiscard]] constexpr bool equal(T a, T b) noexcept {
    return a == b;
}
template <Scalar T> [[nodiscard]] constexpr bool not_equal(T a, T b) noexcept {
    return a != b;
}
template <Real T> [[nodiscard]] constexpr bool less(T a, T b) noexcept {
    return a < b;
}
template <Real T> [[nodiscard]] constexpr bool less_equal(T a, T b) noexcept {
    return a <= b;
}
template <Real T> [[nodiscard]] constexpr bool greater(T a, T b) noexcept {
    return a > b;
}
template <Real T> [[nodiscard]] constexpr bool greater_equal(T a, T b) noexcept {
    return a >= b;
}
[[nodiscard]] constexpr bool logical_and(bool a, bool b) noexcept {
    return a && b;
}
[[nodiscard]] constexpr bool logical_or(bool a, bool b) noexcept {
    return a || b;
}
[[nodiscard]] constexpr bool logical_xor(bool a, bool b) noexcept {
    return a != b;
}
[[nodiscard]] constexpr bool logical_not(bool a) noexcept {
    return !a;
}
template <class T> [[nodiscard]] constexpr T where(bool mask, T yes, T no) {
    return mask ? yes : no;
}

// Comparisons produce one canonical byte per element. As for arithmetic
// vectors, length-one inputs broadcast to the common length.
template <Scalar T> [[nodiscard]] Buffer<Mask> isfinite(VectorView<T> x);
template <Scalar T> void isfinite_into(VectorView<T> x, std::span<Mask> out);
template <Scalar T> [[nodiscard]] Buffer<Mask> isnan(VectorView<T> x);
template <Scalar T> void isnan_into(VectorView<T> x, std::span<Mask> out);
template <Scalar T> [[nodiscard]] Buffer<Mask> isinf(VectorView<T> x);
template <Scalar T> void isinf_into(VectorView<T> x, std::span<Mask> out);

template <Real T> [[nodiscard]] Buffer<Mask> signbit(VectorView<T> x);
template <Real T> void signbit_into(VectorView<T> x, std::span<Mask> out);

template <Scalar T> [[nodiscard]] Buffer<Mask> equal(VectorView<T> x, VectorView<T> y);
template <Scalar T> void equal_into(VectorView<T> x, VectorView<T> y, std::span<Mask> out);
template <Scalar T> [[nodiscard]] Buffer<Mask> not_equal(VectorView<T> x, VectorView<T> y);
template <Scalar T> void not_equal_into(VectorView<T> x, VectorView<T> y, std::span<Mask> out);

template <Real T> [[nodiscard]] Buffer<Mask> less(VectorView<T> x, VectorView<T> y);
template <Real T> void less_into(VectorView<T> x, VectorView<T> y, std::span<Mask> out);
template <Real T> [[nodiscard]] Buffer<Mask> less_equal(VectorView<T> x, VectorView<T> y);
template <Real T> void less_equal_into(VectorView<T> x, VectorView<T> y, std::span<Mask> out);
template <Real T> [[nodiscard]] Buffer<Mask> greater(VectorView<T> x, VectorView<T> y);
template <Real T> void greater_into(VectorView<T> x, VectorView<T> y, std::span<Mask> out);
template <Real T> [[nodiscard]] Buffer<Mask> greater_equal(VectorView<T> x, VectorView<T> y);
template <Real T> void greater_equal_into(VectorView<T> x, VectorView<T> y, std::span<Mask> out);

[[nodiscard]] Buffer<Mask> logical_not(VectorView<Mask> x);
void logical_not_into(VectorView<Mask> x, std::span<Mask> out);

[[nodiscard]] Buffer<Mask> logical_and(VectorView<Mask> x, VectorView<Mask> y);
void logical_and_into(VectorView<Mask> x, VectorView<Mask> y, std::span<Mask> out);
[[nodiscard]] Buffer<Mask> logical_or(VectorView<Mask> x, VectorView<Mask> y);
void logical_or_into(VectorView<Mask> x, VectorView<Mask> y, std::span<Mask> out);
[[nodiscard]] Buffer<Mask> logical_xor(VectorView<Mask> x, VectorView<Mask> y);
void logical_xor_into(VectorView<Mask> x, VectorView<Mask> y, std::span<Mask> out);

template <Scalar T> [[nodiscard]] Buffer<T> where(VectorView<Mask> mask, VectorView<T> yes, VectorView<T> no);
template <Scalar T>
void where_into(VectorView<Mask> mask, VectorView<T> yes, VectorView<T> no, std::span<T> out);

} // namespace radix::arithmetic
