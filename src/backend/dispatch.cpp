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

}  // namespace

bool avx2_enabled() noexcept {
    static const bool result = [] {
        const char* disable = std::getenv("RADIX_DISABLE_SIMD");
        return !(disable && std::string_view(disable) == "1") && available();
    }();
    return result;
}

const char* name() noexcept { return avx2_enabled() ? "avx2" : "scalar"; }

bool fma_enabled() noexcept {
#if defined(RADIX_HAS_FMA)
    static const bool fused = []() -> bool {
        // AVX2 and FMA3 have independent feature bits. avx2_enabled() also
        // checks the OS support for saving XMM and YMM state.
        if (!avx2_enabled()) return false;
        const char* disable = std::getenv("RADIX_DISABLE_FMA");
        if (disable && std::string_view(disable) == "1") return false;
#if defined(_MSC_VER)
        int regs[4];
        __cpuidex(regs, 1, 0);
        return (regs[2] & (1 << 12)) != 0;
#else
        return __builtin_cpu_supports("fma");
#endif
    }();
    return fused;
#else
    return false;
#endif
}

}  // namespace radix::backend
