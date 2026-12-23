#pragma once

#include <complex>
#include <concepts>
#include <limits>
#include <span>

namespace radix {

// The compiled kernels have explicit instantiations for these two formats.
template<class T>
concept Real = std::same_as<T, float> || std::same_as<T, double>;

static_assert(std::numeric_limits<float>::is_iec559 && std::numeric_limits<float>::digits == 24);
static_assert(std::numeric_limits<double>::is_iec559 && std::numeric_limits<double>::digits == 53);

template<Real T>
using VectorView = std::span<const T>;

template<Real T>
using Complex = std::complex<T>;

}  // namespace radix
