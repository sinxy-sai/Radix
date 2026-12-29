#pragma once

#include "core/numeric/compensated.hpp"
#include <cmath>
#include <cstddef>

namespace radix::linalg::detail {
// High and low words of a square trailing block beginning at its
// pivot. Rows have enough zero padding for a final full vector.
struct PairedBlock {
    double* hi;
    double* lo;
    std::size_t size, pitch;
};
using PairedFn = void (*)(PairedBlock) noexcept;
#ifdef RADIX_HAS_AVX512
void paired512(PairedBlock) noexcept;
#endif
#ifdef RADIX_HAS_FMA
void paired256(PairedBlock) noexcept;
#endif

template <class Row> inline void paired_update(PairedBlock b, Row subtract) noexcept {
    const auto diagonal = b.hi[0];
    for (std::size_t i = 1; i < b.size; ++i) {
        const auto offset = i * b.pitch;
        const auto v = numeric::sum(b.hi[offset], b.lo[offset]);
        const auto q = v.hi / diagonal;
        const auto r = std::fma(-q, diagonal, v.hi) + (v.lo - q * b.lo[0]);
        const auto factor = numeric::sum(q, r / diagonal);
        subtract(b.hi + offset + 1, b.lo + offset + 1, b.hi + 1, b.lo + 1, factor, b.size - 1);
    }
}
} // namespace radix::linalg::detail
