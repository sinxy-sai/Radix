#pragma once

#include <radix/core/traits.hpp>
#include <radix/core/error.hpp>
#include <cstddef>
#include <span>
#include <type_traits>

namespace radix {

enum class DType { boolean, int8, uint8, int16, uint16, int32, uint32, int64, uint64,
                   float16, float32, float64, complex64, complex128, integer = int64 };

struct Precision {
    DType storage, accumulator;
    unsigned digits;
    bool needs_product_residual;
};

template<class T> requires (Storage<T> || std::same_as<T, bool>)
inline constexpr DType dtype_of = [] {
    if constexpr (std::same_as<T, bool> || std::same_as<T, Mask>) return DType::boolean;
    else if constexpr (std::integral<T>) {
        if constexpr (sizeof(T) == 1) return std::is_signed_v<T> ? DType::int8 : DType::uint8;
        if constexpr (sizeof(T) == 2) return std::is_signed_v<T> ? DType::int16 : DType::uint16;
        if constexpr (sizeof(T) == 4) return std::is_signed_v<T> ? DType::int32 : DType::uint32;
        return std::is_signed_v<T> ? DType::int64 : DType::uint64;
    } else if constexpr (std::same_as<T, float>) return DType::float32;
    else if constexpr (std::same_as<T, double>) return DType::float64;
    else if constexpr (std::same_as<T, Complex<float>>) return DType::complex64;
    else return DType::complex128;
}();

// Common computation rule for C++ operators, runtime arrays and Python.
[[nodiscard]] constexpr DType computation_type(DType a, DType b) {
    if (a < DType::boolean || a > DType::complex128 || b < DType::boolean || b > DType::complex128) throw std::invalid_argument("invalid dtype");
    const auto wide = [](DType t) {
        return t <= DType::uint64 || t == DType::float64 || t == DType::complex128;
    };
    const bool complex = a >= DType::complex64 || b >= DType::complex64;
    if (wide(a) || wide(b)) return complex ? DType::complex128 : DType::float64;
    return complex ? DType::complex64 : DType::float32;
}

template<DType Code>
using computation_t = std::conditional_t<Code == DType::float32, float,
                      std::conditional_t<Code == DType::float64, double,
                      std::conditional_t<Code == DType::complex64, Complex<float>, Complex<double>>>>;

template<Storage A, Storage B>
using promote_t = computation_t<computation_type(dtype_of<A>, dtype_of<B>)>;

[[nodiscard]] DType promote(std::span<const DType> inputs);
[[nodiscard]] Precision precision(DType dtype);
[[nodiscard]] bool can_cast(DType from, DType to) noexcept;
void convert(VectorView<float> input, std::span<double> output);
void convert(VectorView<double> input, std::span<float> output);

}  // namespace radix
