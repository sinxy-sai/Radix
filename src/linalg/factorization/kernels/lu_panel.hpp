#pragma once

#include <cstddef>

namespace radix::linalg::detail {

// Matrix coordinates are global. The temporary panel contains only
// rows [first,n) and columns [first,end), in column-major order.
// The column pitch must include eight additional entries.
struct LUPanel {
    double* matrix;
    double* panel;
    std::size_t* permutation;
    std::size_t n, first, end, pitch;
};
using PanelFn = int (*)(const LUPanel&);
#ifdef RADIX_HAS_FMA
int panel256(const LUPanel&);
#endif
#ifdef RADIX_HAS_AVX512
int panel512(const LUPanel&);
#endif

} // namespace radix::linalg::detail
