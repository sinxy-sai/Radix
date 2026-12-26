#include "features.hpp"

#include <algorithm>
#include <thread>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <memory>
#endif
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
    CpuInfo info{std::max(1u, std::thread::hardware_concurrency()), 0, 0, 0,
                 avx2_enabled(), fma_enabled(), avx512_enabled(), vnni_enabled()};
    info.neon = neon_enabled();
    info.sve = sve_enabled();
#ifdef _WIN32
    DWORD record_bytes = 0;
    GetLogicalProcessorInformation(nullptr, &record_bytes);
    if (record_bytes) {
        using Record = SYSTEM_LOGICAL_PROCESSOR_INFORMATION;
        const auto count = record_bytes / sizeof(Record);
        std::unique_ptr<Record[]> entries(new (std::nothrow) Record[count]);
        if (entries && GetLogicalProcessorInformation(entries.get(), &record_bytes)) {
            for (std::size_t i = 0; i < record_bytes / sizeof(Record); ++i) {
                const auto& r = entries[i];
                info.physical_cores += r.Relationship == RelationProcessorCore;
                info.numa_nodes += r.Relationship == RelationNumaNode;
                info.shared_l3_groups += r.Relationship == RelationCache && r.Cache.Level == 3;
            }
        }
    }
#endif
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
