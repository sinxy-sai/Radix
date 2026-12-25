#include "features.hpp"

#include <algorithm>
#include <thread>
#if defined(RADIX_HAS_AVX2) && defined(_MSC_VER)
#include <intrin.h>
#elif defined(RADIX_HAS_AVX2)
#include <cpuid.h>
#endif

namespace radix::backend {
namespace {
#ifdef RADIX_HAS_AVX2
struct Registers { unsigned a, b, c, d; };
Registers query(unsigned leaf, unsigned index = 0) noexcept {
#ifdef _MSC_VER
    int regs[4];
    __cpuidex(regs, static_cast<int>(leaf), static_cast<int>(index));
    return {unsigned(regs[0]), unsigned(regs[1]), unsigned(regs[2]), unsigned(regs[3])};
#else
    Registers r{};
    __cpuid_count(leaf, index, r.a, r.b, r.c, r.d);
    return r;
#endif
}
#endif

CpuInfo detect() noexcept {
    CpuInfo info{std::thread::hardware_concurrency(), 0, 0, 0,
                 avx2_enabled(), fma_enabled(), avx512_enabled(), vnni_enabled()};
#ifdef RADIX_HAS_AVX2
    // CPUID deterministic cache parameters for the current logical CPU.
    const auto root = query(0);
    const bool amd = root.b == 0x68747541 && root.d == 0x69746e65 && root.c == 0x444d4163;
    const unsigned leaf = amd && query(0x80000000u).a >= 0x8000001du ? 0x8000001du : 4u;
    if (leaf == 4 && root.a < 4) return info;
    for (unsigned index = 0; index < 32; ++index) {
        const auto r = query(leaf, index);
        const unsigned type = r.a & 31, level = (r.a >> 5) & 7;
        if (!type) break;
        if (type != 1 && type != 3) continue;
        const auto bytes = (std::size_t(r.c) + 1) * ((r.b & 4095) + 1)
                         * (((r.b >> 12) & 1023) + 1) * ((r.b >> 22) + 1);
        if (level == 1) info.l1_data_bytes = std::max(info.l1_data_bytes, bytes);
        if (level == 2) info.l2_bytes = std::max(info.l2_bytes, bytes);
        if (level == 3) info.l3_bytes = std::max(info.l3_bytes, bytes);
    }
#endif
    return info;
}
}  // namespace

const CpuInfo& cpu_info() noexcept {
    static const auto info = detect();
    return info;
}

}  // namespace radix::backend
