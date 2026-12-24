#include <radix/elementary.hpp>
#include "elementwise.hpp"
#include "sqrt_kernel.hpp"

namespace radix::elementary {

template<Real T>
T sqrt(T x) noexcept {
    return detail::scalar_sqrt(x);
}

RADIX_SIMD_UNARY(sqrt);

}  // namespace radix::elementary
