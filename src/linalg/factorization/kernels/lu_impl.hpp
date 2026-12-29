#pragma once

#include "lu_panel.hpp"
#include "core/backend/simd/fp64.hpp"
#include "core/backend/simd/transpose4.hpp"
#include <radix/linalg/factorization.hpp>
#include <algorithm>
#include <cmath>

namespace radix::linalg::detail {
namespace {
using namespace backend::simd;

void transpose_panel(const double* src, std::size_t rows, std::size_t cols, std::size_t ld, double* dst,
                     std::size_t pitch) noexcept {
    std::size_t i = 0;
    for (; i + 4 <= rows; i += 4) {
        std::size_t j = 0;
        for (; j + 4 <= cols; j += 4) {
            Columns4::load(src + i * ld + j, ld).store(dst + j * pitch + i, pitch);
        }
        for (; j < cols; ++j)
            for (unsigned k = 0; k < 4; ++k) dst[j * pitch + i + k] = src[(i + k) * ld + j];
    }
    for (; i < rows; ++i)
        for (std::size_t j = 0; j < cols; ++j) dst[j * pitch + i] = src[i * ld + j];
}

double pivot_size(const double* col, std::size_t rows) noexcept {
    V a = splat(0.), b = a;
    std::size_t i = 0;
    for (; i + 2 * lanes <= rows; i += 2 * lanes) {
        a = greater(a, absolute(unaligned(col + i)));
        b = greater(b, absolute(unaligned(col + i + lanes)));
    }
    if (i < rows) a = greater(a, absolute(unaligned(col + i)));
    if (i + lanes < rows) b = greater(b, absolute(unaligned(col + i + lanes)));
    return peak_lane(greater(a, b));
}

void multipliers(double* col, std::size_t rows, double diag) noexcept {
    const V divisor = splat(diag);
    for (std::size_t i = 0; i < rows; i += lanes) {
#ifdef RADIX_SIMD_512
        write_unaligned(col + i, _mm512_div_pd(unaligned(col + i), divisor));
#else
        write_unaligned(col + i, _mm256_div_pd(unaligned(col + i), divisor));
#endif
    }
}

} // namespace

#ifdef RADIX_SIMD_512
int panel512(const LUPanel& p) {
#else
int panel256(const LUPanel& p) {
#endif
    const auto n = p.n, ld = p.pitch, h = n - p.first, w = p.end - p.first;
    auto* const data = p.matrix + p.first * n + p.first;
    transpose_panel(data, h, w, n, p.panel, ld);
    // The active columns all end at row h. Leave a vector of
    // zeroes there so a shrinking panel needs no scalar remainder.
    // The pitch reserves at least eight extra rows for this purpose.
    for (std::size_t j = 0; j < w; ++j) write_unaligned(p.panel + j * ld + h, splat(0.));
    int parity = 1;
    for (std::size_t j = 0; j < w; ++j) {
        auto* col = p.panel + j * ld;
        const auto largest = pivot_size(col + j, h - j);
        if (!std::isfinite(largest)) throw LinAlgError("overflow during LU factorization");
        if (!largest) {
            parity = 0;
            continue;
        }
        // The first exact match gives the same tie rule as a scalar
        // maximum scan. Do not swap the stale copy of this panel.
        auto pivot = j;
        while (pivot < h && std::abs(col[pivot]) != largest) ++pivot;
        if (pivot == h) throw LinAlgError("nonfinite pivot during LU factorization");
        if (pivot != j) {
            const auto row = p.first + j, replacement = p.first + pivot;
            auto* a = p.matrix + row * n;
            auto* b = p.matrix + replacement * n;
            std::swap_ranges(a, a + p.first, b);
            std::swap_ranges(a + p.end, a + n, b + p.end);
            for (std::size_t k = 0; k < w; ++k) std::swap(p.panel[k * ld + j], p.panel[k * ld + pivot]);
            std::swap(p.permutation[row], p.permutation[replacement]);
            parity = -parity;
        }
        multipliers(col + j + 1, h - j - 1, col[j]);
        for (auto k = j + 1; k < w; ++k) {
            double* other = p.panel + k * ld;
            const V value = splat(other[j]);
            for (auto i = j + 1; i < h; i += lanes)
                write_unaligned(other + i, minus_product(value, unaligned(col + i), unaligned(other + i)));
        }
    }
    transpose_panel(p.panel, w, h, ld, data, n);
    return parity;
}

} // namespace radix::linalg::detail
