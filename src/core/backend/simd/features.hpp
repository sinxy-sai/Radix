#pragma once

#include <radix/core/backend.hpp>
#include "core/execution/context.hpp"

namespace radix::backend {

// CPU and OS feature check. Keep SIMD instructions out of the dispatch unit.
bool avx2_enabled() noexcept;
bool avx512_enabled() noexcept;
bool vnni_enabled() noexcept;
bool neon_enabled() noexcept;
bool sve_enabled() noexcept;

// Hardware capabilities are process-wide. A scoped limit must never
// influence a cached feature check or a different caller's kernel choice.
inline bool use_fma() noexcept {
    return execution::detail::active.simd != execution::Simd::scalar && fma_enabled();
}
inline bool use_avx512() noexcept {
    return execution::detail::active.simd == execution::Simd::automatic && avx512_enabled();
}
inline bool use_vnni() noexcept {
    return execution::detail::active.simd == execution::Simd::automatic && vnni_enabled();
}

}  // namespace radix::backend
