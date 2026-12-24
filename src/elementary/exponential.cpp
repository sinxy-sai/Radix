#include <radix/elementary.hpp>
#include "backend/scalar/elementwise.hpp"

namespace radix::elementary {

#ifdef RADIX_HAS_FMA
namespace detail {
bool resolve_native() noexcept;
}
#endif

RADIX_SIMD_UNARY(exp);
RADIX_SIMD_UNARY(expm1);
RADIX_SIMD_UNARY(exp2);

template<Real T>
Buffer<T> log(VectorView<T> x) {
    const auto scalar = [](T a) { return log<T>(a); };
#ifdef RADIX_HAS_FMA
    if constexpr (std::same_as<T, float>) {
        if (x.size() == 1) {
            auto out = memory::detail::BufferAccess::output<T>(1);
            out[0] = scalar(x[0]);
            return out;
        }
        if (x.size() >= 2 && x.size() <= 5 &&
            (&detail::functions() == &detail::native || detail::resolve_native())) {
            switch (x.size()) {
                case 2: {
                    if (x[0] > 0 && x[1] > 0) return backend::avx2::tiny_log<2>(x.data(), +scalar);
                    // At most one ordinary logarithm remains. Skip the vector
                    // polynomial and repair pass when either input is outside the domain.
                    auto out = memory::detail::BufferAccess::output<T>(2);
                    out[0] = scalar(x[0]);
                    out[1] = scalar(x[1]);
                    return out;
                }
                case 3: return backend::avx2::tiny_log<3>(x.data(), +scalar);
                case 4: return backend::avx2::tiny_log<4>(x.data(), +scalar);
                case 5: return backend::avx2::tiny_log<5>(x.data(), +scalar);
            }
        }
    }
#endif
    return backend::scalar::map<backend::Op::log>(x, scalar);
}
template float log(float) noexcept;
template double log(double) noexcept;
template Buffer<float> log(VectorView<float>);
template Buffer<double> log(VectorView<double>);

RADIX_SIMD_UNARY(log1p);
RADIX_SIMD_UNARY(log2);
RADIX_SIMD_UNARY(log10);
RADIX_SIMD_BINARY(pow);

}  // namespace radix::elementary
