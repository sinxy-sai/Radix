#pragma once

#include <radix/core/buffer.hpp>
#include "simd/features.hpp"

namespace radix::backend {

enum class Op { none, abs, trunc, floor, ceil, round, add, subtract, multiply, divide, fmod,
                sqrt, exp, exp2, expm1, log, log2, log10, log1p, pow,
                sin, cos, tan, asin, acos, atan, atan2 };

template<Real T> using Unary = T (*)(T);
template<Real T> using Binary = T (*)(T, T);

}  // namespace radix::backend
