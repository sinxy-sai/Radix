#include <radix/core/backend.hpp>
#include "features.hpp"

#include <cstdlib>
#ifdef RADIX_HAS_SVE
#include <sys/auxv.h>
#include <asm/hwcap.h>
#endif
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

bool avx512_enabled() noexcept {
#ifdef RADIX_HAS_AVX512
    static const bool available512 = [] {
        if (!fma_enabled()) return false;
        const char* disable = std::getenv("RADIX_DISABLE_AVX512");
        if (disable && std::string_view(disable) == "1") return false;
#if defined(_MSC_VER)
        // XMM/YMM, opmask, high ZMM and ZMM16-31 must be saved by the OS.
        if ((_xgetbv(0) & 0xe6) != 0xe6) return false;
        int regs[4];
        __cpuidex(regs, 7, 0);
        // MSVC /arch:AVX512 permits F, DQ, CD, BW and VL.
        constexpr unsigned required = 0xd0030000u;
        return (static_cast<unsigned>(regs[1]) & required) == required;
#else
        return __builtin_cpu_supports("avx512f") != 0;
#endif
    }();
    return available512;
#else
    return false;
#endif
}

bool vnni_enabled() noexcept {
#if defined(RADIX_HAS_VNNI)
    static const bool enabled = []() -> bool {
        if (!avx512_enabled()) return false;
#if defined(_MSC_VER)
        int regs[4];
        __cpuidex(regs, 7, 0);
        return (regs[2] & (1 << 11)) != 0;
#else
        return __builtin_cpu_supports("avx512vnni") != 0;
#endif
    }();
    return enabled;
#else
    return false;
#endif
}

bool neon_enabled() noexcept {
#ifdef RADIX_HAS_NEON
    static const bool enabled = [] {
        const char* disabled = std::getenv("RADIX_DISABLE_SIMD");
        return !disabled || std::string_view(disabled) != "1";
    }();
    return enabled;
#else
    return false;
#endif
}

bool sve_enabled() noexcept {
#ifdef RADIX_HAS_SVE
    static const bool enabled = [] {
        for (auto key : {"RADIX_DISABLE_SIMD", "RADIX_DISABLE_SVE"}) {
            const char* flag = std::getenv(key);
            if (flag && std::string_view(flag) == "1") return false;
        }
        return (getauxval(AT_HWCAP) & HWCAP_SVE) != 0;
    }();
    return enabled;
#else
    return false;
#endif
}

const char* name() noexcept {
    if (sve_enabled()) return "sve";
    if (neon_enabled()) return "neon";
    return avx512_enabled() ? "avx512" : avx2_enabled() ? "avx2" : "scalar";
}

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
