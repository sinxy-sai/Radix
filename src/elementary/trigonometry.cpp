#include <radix/elementary.hpp>
#include <radix/core/backend.hpp>
#include "elementwise.hpp"

namespace radix::elementary {

RADIX_SIMD_UNARY(sin);
RADIX_SIMD_UNARY(cos);
RADIX_SIMD_UNARY(tan);
RADIX_SIMD_UNARY(asin);
RADIX_SIMD_UNARY(acos);
RADIX_SIMD_UNARY(atan);
RADIX_SIMD_BINARY(atan2);

}  // namespace radix::elementary
