#pragma once

#include <cstddef>
#include <cstdint>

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
std::uint64_t finish512(const double* h, const double* l, double* out, std::size_t width,
                        double bias, double bound) noexcept;
std::uint64_t narrow512(const double* h, float* out, std::size_t width, double bound) noexcept;
struct RowRange { double peak, row_sum; };
RowRange rows512(double* dst, std::size_t stride, const float* src, std::size_t pitch,
                 std::size_t depth) noexcept;
double pack512(double* dst, const float* src, std::size_t stride, std::size_t depth, bool two) noexcept;
double pack512(double* dst, const double* src, std::size_t stride,
               std::size_t depth, std::size_t rows, bool two) noexcept;
bool unit512(double* dst, const double* src, std::size_t stride, std::size_t k,
             double* high, double* low, double bias) noexcept;
#endif

}  // namespace radix::linalg::detail::simd
