#include <radix/elementary.hpp>
#include "backend/scalar/elementwise.hpp"

namespace radix::elementary {

RADIX_SIMD_UNARY(exp);
RADIX_SIMD_UNARY(expm1);
RADIX_SIMD_UNARY(exp2);
RADIX_SIMD_UNARY(log);
RADIX_SIMD_UNARY(log1p);
RADIX_SIMD_UNARY(log2);
RADIX_SIMD_UNARY(log10);
RADIX_SIMD_BINARY(pow);

}  // namespace radix::elementary
