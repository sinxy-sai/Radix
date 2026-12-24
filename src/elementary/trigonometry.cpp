#include <radix/elementary.hpp>
#include <radix/core/backend.hpp>
#include "elementwise.hpp"

namespace radix::elementary {

RADIX_SIMD_UNARY(sin);
RADIX_SIMD_UNARY(cos);
RADIX_SIMD_UNARY(tan);
RADIX_SIMD_UNARY(asin);

template<Real T>
Buffer<T> acos(VectorView<T> x) {
#ifdef RADIX_HAS_FMA
    if constexpr (std::same_as<T, double>) {
        // The ordinary path resolves the native table on the first scalar call.
        if (!x.empty() && x.size() < 4 && &detail::functions() == &detail::native) {
            auto out = memory::detail::BufferAccess::output<T>(x.size());
            if (x.size() == 1) out[0] = detail::tiny_acos(x[0]);
            else detail::tiny_acos_pair(x.data(), out.data());
            if (x.size() == 3) out[2] = detail::tiny_acos(x[2]);
            return out;
        }
    }
#endif
    return detail::map<backend::Op::acos>(x, [](T a) { return acos<T>(a); });
}
template float acos(float) noexcept;
template double acos(double) noexcept;
template Buffer<float> acos(VectorView<float>);
template Buffer<double> acos(VectorView<double>);

RADIX_SIMD_UNARY(atan);
RADIX_SIMD_BINARY(atan2);

}  // namespace radix::elementary
