#include <radix/core/backend.hpp>
#include "dispatch.hpp"

#include <cstdlib>
#include <string_view>
#if defined(RADIX_HAS_AVX2) && defined(_MSC_VER)
#include <intrin.h>
#endif

namespace radix::backend {
namespace {

bool available() noexcept {
#if !defined(RADIX_HAS_AVX2)
    return false;
#elif defined(_MSC_VER)
    int regs[4];
    __cpuid(regs, 0);
    if (regs[0] < 7) return false;
    __cpuidex(regs, 1, 0);
    constexpr int avx_osxsave = (1 << 28) | (1 << 27);
    if ((regs[2] & avx_osxsave) != avx_osxsave || (_xgetbv(0) & 6) != 6) return false;
    __cpuidex(regs, 7, 0);
    return (regs[1] & (1 << 5)) != 0;
#else
    return __builtin_cpu_supports("avx2");
#endif
}

bool enabled() noexcept {
    static const bool result = [] {
        const char* disable = std::getenv("RADIX_DISABLE_SIMD");
        return !(disable && std::string_view(disable) == "1") && available();
    }();
    return result;
}

}  // namespace

const char* name() noexcept { return enabled() ? "avx2" : "scalar"; }

template<Real T>
std::size_t prefix(Op op, VectorView<T> a, VectorView<T> b, std::span<T> out,
                   Unary<T> fallback, Binary<T> binary) noexcept {
#ifdef RADIX_HAS_AVX2
    if (enabled()) return avx2::prefix(op, a, b, out, fallback, binary);
#else
    (void)op; (void)a; (void)b; (void)out; (void)fallback; (void)binary;
#endif
    return 0;
}

template std::size_t prefix(Op, VectorView<float>, VectorView<float>, std::span<float>,
                            Unary<float>, Binary<float>) noexcept;
template std::size_t prefix(Op, VectorView<double>, VectorView<double>, std::span<double>,
                            Unary<double>, Binary<double>) noexcept;

}  // namespace radix::backend
