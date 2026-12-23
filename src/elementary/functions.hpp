#pragma once

#include <radix/core/backend.hpp>

namespace radix::elementary::detail {

struct Functions {
    using Unary = double (*)(double) noexcept;
    Unary sin, cos, tan, asin, acos, atan;
    double (*atan2)(double, double) noexcept;
    Unary exp, exp2, expm1;
    Unary log, log1p, log2, log10;
    double (*pow)(double, double) noexcept;
};

extern const Functions portable;
#ifdef RADIX_HAS_FMA
extern const Functions fused;
#endif

// Select once. Neither the baseline wrappers nor CPU detection need AVX.
inline const Functions& functions() noexcept {
#ifdef RADIX_HAS_FMA
    static const auto& selected = backend::fma_enabled() ? fused : portable;
    return selected;
#else
    return portable;
#endif
}

}  // namespace radix::elementary::detail
