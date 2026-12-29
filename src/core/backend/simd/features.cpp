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

bool disabled(const char* key) noexcept {
    const char* value = std::getenv(key);
    return value && std::string_view(value) == "1";
}

Capabilities detect_capabilities() noexcept {
    Capabilities flags;
    if (disabled("RADIX_DISABLE_SIMD")) return flags;
#ifdef RADIX_HAS_NEON
    flags.neon = true;
#endif
#ifdef RADIX_HAS_SVE
    flags.sve = !disabled("RADIX_DISABLE_SVE") && (getauxval(AT_HWCAP) & HWCAP_SVE) != 0;
#endif
#ifdef RADIX_HAS_AVX2
#if defined(_MSC_VER)
    int regs[4];
    __cpuid(regs, 0);
    if (regs[0] < 7) return flags;
    __cpuidex(regs, 1, 0);
    constexpr int avx_osxsave = (1 << 28) | (1 << 27);
    if ((regs[2] & avx_osxsave) != avx_osxsave) return flags;
    const auto state = _xgetbv(0);
    if ((state & 6) != 6) return flags;
    [[maybe_unused]] const auto leaf1 = regs[2];
    __cpuidex(regs, 7, 0);
    flags.avx2 = (regs[1] & (1 << 5)) != 0;
#else
    flags.avx2 = __builtin_cpu_supports("avx2") != 0;
#endif
#ifdef RADIX_HAS_FMA
    if (!flags.avx2 || disabled("RADIX_DISABLE_FMA")) return flags;
#if defined(_MSC_VER)
    flags.fma = (leaf1 & (1 << 12)) != 0;
#else
    flags.fma = __builtin_cpu_supports("fma") != 0;
#endif
#endif
#ifdef RADIX_HAS_AVX512
    if (!flags.fma || disabled("RADIX_DISABLE_AVX512")) return flags;
#if defined(_MSC_VER)
    // MSVC /arch:AVX512 permits F, DQ, CD, BW and VL. Windows must
    // also preserve opmask, upper ZMM bits and registers 16 through 31.
    constexpr unsigned required = 0xd0030000u;
    flags.avx512 = (state & 0xe6) == 0xe6 && (static_cast<unsigned>(regs[1]) & required) == required;
#else
    flags.avx512 = __builtin_cpu_supports("avx512f") != 0;
#endif
#endif
#ifdef RADIX_HAS_VNNI
#if defined(_MSC_VER)
    flags.vnni = flags.avx512 && (regs[2] & (1 << 11)) != 0;
#else
    flags.vnni = flags.avx512 && __builtin_cpu_supports("avx512vnni") != 0;
#endif
#endif
#endif
    return flags;
}

} // namespace

const Capabilities hardware = detect_capabilities();

const char* name() noexcept {
    if (sve_enabled()) return "sve";
    if (neon_enabled()) return "neon";
    return avx512_enabled() ? "avx512" : avx2_enabled() ? "avx2" : "scalar";
}

bool fma_enabled() noexcept {
    return hardware.fma;
}

} // namespace radix::backend
