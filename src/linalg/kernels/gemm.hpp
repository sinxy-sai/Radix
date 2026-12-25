#pragma once

#include <cstddef>

namespace radix::linalg::detail::simd {

inline constexpr std::size_t mc = 32, nc = 64, kc = 1024, panel_cols = 16;

struct Block {
    const double* a;
    const double* b;
    double* high;
    double* low;
    std::size_t stride, rows, depth;
    double bias;
    bool first;
    double merge_bias{};  // nonzero for independently accumulated chunks
    double digit_scale{}; // weight of the upper VNNI digit
};

using Kernel = void (*)(const Block&) noexcept;
#ifdef RADIX_HAS_AVX512
void single512(const Block& block) noexcept;
void grid512(const Block& block) noexcept;
void double512(const Block& block) noexcept;
void paired512(const Block& block) noexcept;
#endif

}  // namespace radix::linalg::detail::simd
