#include <radix/elementary.hpp>
#include "elementwise.hpp"
#include "elementary/scalar/sqrt_kernel.hpp"

namespace radix::elementary {

#if !defined(__x86_64__) && !defined(_M_X64)
template<Real T>
T sqrt(T x) noexcept {
    return detail::scalar_sqrt(x);
}
#endif

RADIX_SIMD_UNARY(sqrt);

}  // namespace radix::elementary
