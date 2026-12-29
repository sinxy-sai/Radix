#pragma once

#include <complex>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <limits>
#include <span>

namespace radix {

// The compiled kernels have explicit instantiations for these two formats.
template<class T>
concept Real = std::same_as<T, float> || std::same_as<T, double>;

static_assert(std::numeric_limits<float>::is_iec559 && std::numeric_limits<float>::digits == 24
              && sizeof(float) == sizeof(std::uint32_t));
static_assert(std::numeric_limits<double>::is_iec559 && std::numeric_limits<double>::digits == 53
              && sizeof(double) == sizeof(std::uint64_t));

template<Real T>
using Complex = std::complex<T>;

template<class T>
concept ComplexScalar = std::same_as<T, Complex<float>> || std::same_as<T, Complex<double>>;

template<class T>
concept Scalar = Real<T> || ComplexScalar<T>;

namespace detail {
// Shared by inline expression nodes and the arithmetic scalar kernels.
template<Real T>
[[nodiscard]] Complex<T> complex_multiply(Complex<T> a, Complex<T> b) noexcept;
template<Real T>
[[nodiscard]] Complex<T> complex_divide(Complex<T> a, Complex<T> b) noexcept;
}  // namespace detail

// A byte-addressable mask avoids the packed vector<bool> specialization.
enum class Mask : std::uint8_t { no, yes };

template<class T>
concept Storage = Scalar<T> || std::same_as<T,Mask> || (std::integral<T> && !std::same_as<T, bool> && sizeof(T) <= 8);

template<Storage T>
using VectorView = std::span<const T>;

}  // namespace radix
