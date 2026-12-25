#pragma once

#include <radix/core/backend.hpp>

namespace radix::backend {

// CPU and OS feature check. Keep SIMD instructions out of the dispatch unit.
bool avx2_enabled() noexcept;
bool avx512_enabled() noexcept;
bool vnni_enabled() noexcept;

}  // namespace radix::backend
