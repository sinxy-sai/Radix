#pragma once

#include "../kernel.hpp"
#include <bit>
#include <cstdint>
#include <utility>

namespace radix::gpu::source {

// Store little tables as pairs of exact IEEE words. Device compilers
// may round a decimal literal as float before widening it to double.
template <class Coefficients> void emit_grid(Kernel& out, const char* name, int n, Coefficients values) {
    out << R"(
#if defined(__CUDACC__) || defined(__CUDACC_RTC__)
__device__ const
#elif defined(__HIP__) || defined(__HIP_DEVICE_COMPILE__)
__attribute__((device)) const
#else
__constant
#endif
word_t )"
        << name << "[][2]={\n";
    for (int j = 0; j < n; ++j) {
        auto [high, low] = values(j);
        out << '{' << std::bit_cast<std::uint64_t>(high) << "ULL," << std::bit_cast<std::uint64_t>(low)
            << "ULL},\n";
    }
    out << "};\n";
}

} // namespace radix::gpu::source
