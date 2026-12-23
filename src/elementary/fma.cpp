#include "backend/fma_ops.hpp"
#include "scalar_math.hpp"

namespace radix::elementary::detail {

constinit const Functions fused = kernels<backend::math::Fused>();

}  // namespace radix::elementary::detail
