#include "simd/features.hpp"
#include "core/execution/context.hpp"

#include <array>
#if defined(RADIX_HAS_AVX2) && defined(_MSC_VER)
#include <intrin.h>
#elif defined(RADIX_HAS_AVX2)
#include <cpuid.h>
#endif

namespace radix::backend {
namespace {

// Tune only the measured family/model. ISA availability, OS state and
// user overrides are independent gates, including on a recognized CPU.
bool amd_19h_74h() noexcept {
#ifdef RADIX_HAS_AVX2
    unsigned a, b, c, d;
#ifdef _MSC_VER
    int regs[4];
    __cpuid(regs, 0);
    b = regs[1]; c = regs[2]; d = regs[3];
#else
    if (!__get_cpuid(0, &a, &b, &c, &d)) return false;
#endif
    // "AuthenticAMD" in EBX, EDX, ECX.
    if (b != 0x68747541 || d != 0x69746e65 || c != 0x444d4163) return false;
#ifdef _MSC_VER
    __cpuid(regs, 1);
    a = regs[0];
#else
    if (!__get_cpuid(1, &a, &b, &c, &d)) return false;
#endif
    return (a & 0x0fff0ff0u) == 0x00a70f40u;
#else
    return false;
#endif
}

using Group = tensor::CpuGroup;

// Resolve the CPU-dependent choices once. At the call site only the
// array length and possible broadcast can still change the route.
struct Route {
    Kernel main = Kernel::scalar;
    unsigned minimum = 0, short_end = 0, wide_start = 0;
};

struct Policy {
    bool tuned = false;
    std::array<Route, tensor::operations.size()> single{}, dual{};

    Policy() noexcept {
        if (sve_enabled() || neon_enabled()) {
            const auto path = sve_enabled() ? Kernel::sve : Kernel::neon;
            for (auto op : {Op::add, Op::subtract, Op::multiply, Op::divide, Op::multiply_add,
                            Op::abs, Op::ceil, Op::floor, Op::trunc, Op::round, Op::sqrt}) {
                single[static_cast<unsigned>(op)] = {path, 4};
                dual[static_cast<unsigned>(op)] = {path, 2};
            }
            return;
        }
        if (!avx2_enabled()) return;
        tuned = amd_19h_74h();
        const bool fused = fma_enabled(), wide = avx512_enabled();
        const auto math = fused ? Kernel::avx2_fma : Kernel::avx2;
        for (bool fp32 : {false, true}) {
            const unsigned lanes = fp32 ? 8 : 4;
            auto& table = fp32 ? single : dual;
            for (std::size_t i = 0; i < tensor::operations.size(); ++i) {
                const auto op = static_cast<Op>(i);
                const auto group = tensor::operations[i].cpu;
                auto& route = table[static_cast<unsigned>(op)];
                switch (group) {
                    case Group::scalar: break;
                    case Group::root:
                    case Group::ternary:
                        route = {Kernel::avx2, lanes};
                        break;
                    case Group::basic:
                    case Group::rounding:
                        route = {Kernel::avx2, lanes};
                        if (wide && !(tuned && group == Group::rounding)) route.wide_start = 8 * lanes;
                        break;
                    case Group::remainder:
                        if (fused) route = {Kernel::avx2_fma, lanes};
                        break;
                    case Group::short_math:
                        route = {math, 4};
                        if (fused) {
                            route.short_end = short_limit;
                            if (op == (fp32 ? Op::log : Op::acos)) route.minimum = 2;
                        }
                        break;
                    case Group::wide_float:
                        route = {math, 4};
                        if (fp32 && wide) route.wide_start = tuned ? 16 : 32;
                        break;
                    case Group::elementary:
                        route = {math, 4};
                        break;
                }
            }
        }
    }
};

const Policy& policy() noexcept {
    static const Policy host{};
    return host;
}

}  // namespace

const char* cpu_profile() noexcept { return policy().tuned ? "amd_19h_74h" : "generic"; }

const char* kernel_name(Kernel kernel) noexcept {
    switch (kernel) {
        case Kernel::neon: return "neon";
        case Kernel::sve: return "sve";
        case Kernel::avx2: return "avx2";
        case Kernel::avx2_fma: return "avx2_fma";
        case Kernel::short_fma: return "short_fma";
        case Kernel::avx512: return "avx512";
        default: return "scalar";
    }
}

Kernel select(Op op, unsigned bits, std::size_t n, bool broadcast) noexcept {
    if ((bits != 32 && bits != 64) || op < Op::add || op >= Op::count) return Kernel::scalar;
    const auto& host = policy();
    const auto& route = (bits == 32 ? host.single : host.dual)[static_cast<unsigned>(op)];
    if (n < route.minimum || !n) return Kernel::scalar;
    const auto cap = execution::detail::active.simd;
    if (cap == execution::Simd::scalar) return Kernel::scalar;
    if (n <= route.short_end) return Kernel::short_fma;
    if (route.wide_start && n >= route.wide_start && !broadcast && cap == execution::Simd::automatic) return Kernel::avx512;
    return route.main;
}

}  // namespace radix::backend
