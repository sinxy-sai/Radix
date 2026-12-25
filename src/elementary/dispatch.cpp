#include "kernels/dispatch.hpp"
#include "scalar_math.hpp"
#include <radix/core/backend.hpp>

namespace radix::backend {

template<Real T>
std::size_t prefix(Op op, VectorView<T> a, VectorView<T> b, std::span<T> out,
                   Unary<T> fallback, Binary<T> binary) noexcept {
#ifdef RADIX_HAS_AVX512
    if constexpr (std::same_as<T, float>) {
        if ((op == Op::sin || op == Op::cos || op == Op::tan || op == Op::exp) && a.size() >= 32 &&
            fallback && avx512_enabled()) return avx512::float_prefix(op, a, out, fallback);
    }
#endif
#ifdef RADIX_HAS_AVX2
    if (avx2_enabled()) return avx2::prefix(op, a, b, out, fallback, binary);
#else
    (void)op; (void)a; (void)b; (void)out; (void)fallback; (void)binary;
#endif
    return 0;
}

template std::size_t prefix(Op, VectorView<float>, VectorView<float>, std::span<float>,
                            Unary<float>, Binary<float>) noexcept;
template std::size_t prefix(Op, VectorView<double>, VectorView<double>, std::span<double>,
                            Unary<double>, Binary<double>) noexcept;

}  // namespace radix::backend

namespace radix::elementary::detail {
#ifdef RADIX_HAS_FMA
namespace {

constexpr Functions portable = kernels<backend::math::Portable>();

const Functions* select_table() noexcept {
    const auto* table = backend::fma_enabled() ? &native : &portable;
    selected.store(table, std::memory_order_relaxed);
    return table;
}

// A caller from a global constructor, or concurrent first callers, may
// enter this table. The CPU/OS check itself uses thread-safe local statics.
template<auto Member, class... Args>
double resolve(Args... args) noexcept {
    return (select_table()->*Member)(args...);
}

constexpr Functions first_call{
    resolve<&Functions::sin>, resolve<&Functions::cos>, resolve<&Functions::tan>,
    resolve<&Functions::asin>, resolve<&Functions::acos>, resolve<&Functions::atan>,
    resolve<&Functions::atan2>, resolve<&Functions::exp>, resolve<&Functions::exp2>,
    resolve<&Functions::expm1>, resolve<&Functions::log>, resolve<&Functions::log1p>,
    resolve<&Functions::log2>, resolve<&Functions::log10>, resolve<&Functions::pow>};

}  // namespace
constinit std::atomic<const Functions*> selected{&first_call};

// A short array can arrive before any scalar call has selected the table.
bool resolve_native() noexcept {
    return &functions() != &portable && select_table() == &native;
}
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
template double fallback<&Functions::exp2>(double) noexcept;
template double fallback<&Functions::expm1>(double) noexcept;
template double fallback<&Functions::log>(double) noexcept;
template double fallback<&Functions::log1p>(double) noexcept;
template double fallback<&Functions::log2>(double) noexcept;
template double fallback<&Functions::log10>(double) noexcept;
template double fallback<&Functions::sin>(double) noexcept;
template double fallback<&Functions::cos>(double) noexcept;
template double fallback<&Functions::tan>(double) noexcept;
template double fallback<&Functions::asin>(double) noexcept;
template double fallback<&Functions::acos>(double) noexcept;
template double fallback<&Functions::atan>(double) noexcept;
}  // namespace radix::elementary::detail
