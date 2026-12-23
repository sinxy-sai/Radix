#pragma once

#include <complex>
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
concept Scalar = Real<T> || std::same_as<T, Complex<float>> || std::same_as<T, Complex<double>>;

template<Scalar T>
using VectorView = std::span<const T>;

}  // namespace radix
