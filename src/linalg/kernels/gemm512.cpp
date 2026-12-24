#define RADIX_GEMM_WIDE
#include "registers.hpp"

namespace radix::linalg::detail::simd {

void single512(const Block& p) noexcept { panel_kernel<false>(p); }
void double512(const Block& p) noexcept { panel_kernel<true>(p); }

}  // namespace radix::linalg::detail::simd
