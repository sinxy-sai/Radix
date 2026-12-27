#pragma once

#include <radix/core/buffer.hpp>
#include "simd/features.hpp"

namespace radix::backend {

template<Real T> using Unary = T (*)(T);
template<Real T> using Binary = T (*)(T, T);

}  // namespace radix::backend
