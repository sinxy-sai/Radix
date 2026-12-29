#pragma once

#include <radix/core/backend.hpp>
#include "core/execution/context.hpp"

namespace radix::backend {

// The baseline translation unit takes a single snapshot of the
// processor and OS register state when loading the library.
struct Capabilities {
    bool avx2{}, fma{}, avx512{}, vnni{}, neon{}, sve{};
};
extern const Capabilities hardware;

inline bool avx2_enabled() noexcept {
    return hardware.avx2;
}
inline bool avx512_enabled() noexcept {
    return hardware.avx512;
}
inline bool vnni_enabled() noexcept {
    return hardware.vnni;
}
inline bool neon_enabled() noexcept {
    return hardware.neon;
}
inline bool sve_enabled() noexcept {
    return hardware.sve;
}

// Hardware capabilities are process-wide. A scoped limit must never
// influence a cached feature check or a different caller's kernel choice.
inline bool use_avx2() noexcept {
    return execution::detail::active.simd != execution::Simd::scalar && avx2_enabled();
}
inline bool use_fma() noexcept {
    return execution::detail::active.simd != execution::Simd::scalar && hardware.fma;
}
inline bool use_avx512() noexcept {
    return execution::detail::active.simd == execution::Simd::automatic && avx512_enabled();
}
inline bool use_vnni() noexcept {
    return execution::detail::active.simd == execution::Simd::automatic && vnni_enabled();
}

} // namespace radix::backend
