#include <radix/elementary.hpp>
#include <radix/core/backend.hpp>
#include "backend/scalar/elementwise.hpp"
#include "scalar_math.hpp"

namespace radix::elementary {

namespace detail {
#ifdef RADIX_HAS_FMA
namespace {

constexpr Functions portable = kernels<backend::math::Portable>();

// A caller from a global constructor, or concurrent first callers, may
// enter this table. The CPU/OS check itself uses thread-safe local statics.
template<auto Member, class... Args>
double resolve(Args... args) noexcept {
    const auto* table = backend::fma_enabled() ? &native : &portable;
    selected.store(table, std::memory_order_relaxed);
    return (table->*Member)(args...);
}

constexpr Functions first_call{
    resolve<&Functions::sin>, resolve<&Functions::cos>, resolve<&Functions::tan>,
    resolve<&Functions::asin>, resolve<&Functions::acos>, resolve<&Functions::atan>,
    resolve<&Functions::atan2>, resolve<&Functions::exp>, resolve<&Functions::exp2>,
    resolve<&Functions::expm1>, resolve<&Functions::log>, resolve<&Functions::log1p>,
    resolve<&Functions::log2>, resolve<&Functions::log10>, resolve<&Functions::pow>};

}  // namespace
constinit std::atomic<const Functions*> selected{&first_call};
#else
constinit std::atomic<const Functions*> selected{&native};
#endif

// Keep the indirect call out of the inline caller. On MSVC this lets
// both sides of dispatch compile to tail jumps without a stack frame.
template<Functions::Unary Functions::*Member>
double fallback(double x) noexcept {
    return (functions().*Member)(x);
}
template double fallback<&Functions::exp>(double) noexcept;
template double fallback<&Functions::log>(double) noexcept;
template double fallback<&Functions::log10>(double) noexcept;
}  // namespace detail

RADIX_SIMD_UNARY(sin);
RADIX_SIMD_UNARY(cos);
RADIX_SIMD_UNARY(tan);
RADIX_SIMD_UNARY(asin);
RADIX_SIMD_UNARY(acos);
RADIX_SIMD_UNARY(atan);
RADIX_SIMD_BINARY(atan2);

}  // namespace radix::elementary
