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
        if (x.size() >= 2 && (&detail::functions() == &detail::native || detail::resolve_native())) {
            if (x.size() == 2) return backend::avx2::tiny_log<2>(x.data(), +scalar);
            switch (x.size()) {
                case 3: return backend::avx2::tiny_log<3>(x.data(), +scalar);
                case 4: return backend::avx2::tiny_log<4>(x.data(), +scalar);
                case 5: return backend::avx2::tiny_log<5>(x.data(), +scalar);
                case 6: return backend::avx2::tiny_log<6>(x.data(), +scalar);
                case 7: return backend::avx2::tiny_log<7>(x.data(), +scalar);
                case 8: return backend::avx2::tiny_log<8>(x.data(), +scalar);
                default:
                    if (x.size() <= backend::avx2::short_limit) return backend::avx2::short_log(x, +scalar);
                    return backend::avx2::array_log(x, +scalar);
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
