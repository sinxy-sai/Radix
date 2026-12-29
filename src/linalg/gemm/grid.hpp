#pragma once
#include <radix/core/types.hpp>
#include <cmath>
#include <immintrin.h>
namespace radix::linalg::detail::simd {

// If all entries of a matrix lie on a common power-of-two grid, and
// their integer coefficients fit in 'bits', the product of two such
// matrices can sometimes be accumulated exactly with ordinary FMAs.
// The probe only accepts after checking every entry, excluding padding.
template <Real T>
inline bool on_grid(const T* ptr, std::size_t rows, std::size_t cols, std::size_t stride, double peak,
                    int bits) noexcept {
    // Spacing 2^(floor(log2(peak))+1-bits). Adding any entry keeps the
    // biased value in the same binade. Subtracting the bias is exact.
    const double offset = std::scalbn(1.5, std::ilogb(peak) + 53 - bits);
    const auto bias = _mm256_set1_pd(offset);
    for (std::size_t i = 0; i < rows; ++i) {
        const auto* row = ptr + i * stride;
        std::size_t j = 0;
        for (; j + 4 <= cols; j += 4) {
            const auto x = [&] {
                if constexpr (std::same_as<T, float>)
                    return _mm256_cvtps_pd(_mm_loadu_ps(row + j));
                else
                    return _mm256_loadu_pd(row + j);
            }();
            const auto rounded = _mm256_sub_pd(_mm256_add_pd(x, bias), bias);
            if (_mm256_movemask_pd(_mm256_cmp_pd(x, rounded, _CMP_NEQ_UQ))) return false;
        }
        for (; j < cols; ++j)
            if ((row[j] + offset) - offset != row[j]) return false;
    }
    return true;
}

} // namespace radix::linalg::detail::simd
