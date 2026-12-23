#include <radix/elementary.hpp>
#include "backend/scalar/elementwise.hpp"
#include "scalar_math.hpp"

namespace radix::elementary {

constinit const detail::Functions detail::portable = detail::kernels<backend::math::Portable>();

#ifdef RADIX_HAS_FMA
namespace detail {
namespace {

// A caller from a global constructor, or concurrent first callers, may
// enter this table. The CPU/OS check itself uses thread-safe local statics.
template<auto Member, class... Args>
double resolve(Args... args) noexcept {
    const auto* table = backend::fma_enabled() ? &fused : &portable;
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
}  // namespace detail
#else
constinit std::atomic<const detail::Functions*> detail::selected{&detail::portable};
#endif

RADIX_SIMD_UNARY(sin);
RADIX_SIMD_UNARY(cos);
RADIX_SIMD_UNARY(tan);
RADIX_SIMD_UNARY(asin);
RADIX_SIMD_UNARY(acos);
RADIX_SIMD_UNARY(atan);
RADIX_SIMD_BINARY(atan2);

}  // namespace radix::elementary
