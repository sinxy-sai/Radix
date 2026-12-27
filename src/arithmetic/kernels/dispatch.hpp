#pragma once

#include "core/backend/operations.hpp"
#include <radix/arithmetic/detail/dispatch.hpp>
#include <bit>
#include <cstdint>
#include <type_traits>

namespace radix::backend::avx2 {

// Apply the input sign to a non-negative magnitude without a libm call.
template<Real T> inline T signed_magnitude(T value, T input) noexcept {
    using U = std::conditional_t<std::same_as<T, float>, std::uint32_t, std::uint64_t>;
    constexpr U sign = U{1} << (8 * sizeof(U) - 1);
    return std::bit_cast<T>((std::bit_cast<U>(value) & ~sign) | (std::bit_cast<U>(input) & sign));
}

template<Real T>
std::size_t arithmetic_prefix(Op op, VectorView<T> a, VectorView<T> b, std::span<T> out) noexcept;

template<Real T>
std::size_t remainder_prefix(Op op, VectorView<T> a, VectorView<T> b, std::span<T> out,
                             std::span<T> second = {}) noexcept;

template<Real T>
std::size_t multiply_add_prefix(VectorView<T> x, VectorView<T> y, VectorView<T> z, std::span<T> out) noexcept;

template<Real T>
std::size_t fma_prefix(VectorView<T> x, VectorView<T> y, VectorView<T> z, std::span<T> out) noexcept;

template<Real T>
std::size_t clip_prefix(VectorView<T> x, VectorView<T> lo, VectorView<T> hi, std::span<T> out) noexcept;

}  // namespace radix::backend::avx2

namespace radix::arithmetic::detail {
template<bool Nearest, Real T> T integer_remainder(T x, T y) noexcept;
}  // namespace radix::arithmetic::detail

namespace radix::backend::avx512 {
template<Real T>
std::size_t remainder_prefix(Op op, VectorView<T> a, VectorView<T> b, std::span<T> out,
                             std::span<T> second = {}) noexcept;

template<Real T>
std::size_t ternary_prefix(Op op, VectorView<T> a, VectorView<T> b, VectorView<T> c, std::span<T> out) noexcept;

template<Real T>
std::size_t arithmetic_prefix(Op op, VectorView<T> a, VectorView<T> b, std::span<T> out) noexcept;
}  // namespace radix::backend::avx512
