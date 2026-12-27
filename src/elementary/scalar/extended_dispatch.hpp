#pragma once

#include <radix/elementary/detail/dispatch.hpp>
#include "core/backend/operations.hpp"
#include "core/numeric/compensated.hpp"

namespace radix::elementary::detail {

template <backend::Op K, Real T> T portable_hyperbolic(T x) noexcept;
template <Real T> T portable_cbrt(T x) noexcept;

#ifdef RADIX_HAS_FMA
bool resolve_extended() noexcept;
template <backend::Op K, Real T> T native_hyperbolic(T x) noexcept;
template <Real T> T native_cbrt(T x) noexcept;
template <> float native_cbrt(float x) noexcept;
template <> double native_cbrt(double x) noexcept;

// Keep the resolved path a tail call. Argument and feature checks for
// other CPUs must not force a stack frame on every hot invocation.
template <auto Fast, auto Portable, class... Args> RADIX_COLD auto resolve_entry(Args... args) noexcept {
    if (resolve_extended()) return Fast(args...);
    return Portable(args...);
}

template <auto Fast, auto Portable, class... Args>
RADIX_KERNEL_INLINE auto extended_entry(Args... args) noexcept {
    if (&functions() == &native) return Fast(args...);
    return resolve_entry<Fast, Portable>(args...);
}
#endif

} // namespace radix::elementary::detail
