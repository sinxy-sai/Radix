#pragma once

#include <radix/core/types.hpp>

#include <limits>
#include <numbers>

namespace radix::constants {

template<Real T> inline constexpr T pi = std::numbers::pi_v<T>;
template<Real T> inline constexpr T tau = T{2} * pi<T>;
template<Real T> inline constexpr T e = std::numbers::e_v<T>;
template<Real T> inline constexpr T ln2 = std::numbers::ln2_v<T>;
template<Real T> inline constexpr T sqrt2 = std::numbers::sqrt2_v<T>;
template<Real T> inline constexpr T infinity = std::numeric_limits<T>::infinity();
template<Real T> inline constexpr T quiet_nan = std::numeric_limits<T>::quiet_NaN();

}  // namespace radix::constants
