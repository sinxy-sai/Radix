#include "kernels/dispatch.hpp"
#if defined(RADIX_HAS_SVE) || defined(RADIX_HAS_NEON)
#include "backend/simd/arm.hpp"
#endif
#include "scalar_math.hpp"
#include <radix/core/backend.hpp>

#ifdef RADIX_HAS_FMA
namespace radix::elementary::detail {
double tiny_acos(double x) noexcept;
void tiny_acos_pair(const double* x, double* out) noexcept;
}
#endif

namespace radix::backend {

#ifdef RADIX_HAS_FMA
namespace {
template<Real T>
void short_prefix(Op op, VectorView<T> x, std::span<T> out, Unary<T> fallback) noexcept {
    if (op == Op::log) {
        if constexpr (std::same_as<T, float>) {
            switch (x.size()) {
                case 2: return avx2::tiny_log<2>(x.data(), out, fallback);
                case 3: return avx2::tiny_log<3>(x.data(), out, fallback);
                case 4: return avx2::tiny_log<4>(x.data(), out, fallback);
                case 5: return avx2::tiny_log<5>(x.data(), out, fallback);
                case 6: return avx2::tiny_log<6>(x.data(), out, fallback);
                case 7: return avx2::tiny_log<7>(x.data(), out, fallback);
                case 8: return avx2::tiny_log<8>(x.data(), out, fallback);
                default: return avx2::short_log(x, out, fallback);
            }
        } else return avx2::short_unary<Op::log>(x, out, fallback);
    }
    if (op == Op::atan) return avx2::short_unary<Op::atan>(x, out, fallback);
    if constexpr (std::same_as<T, double>) {
        if (x.size() < 4) {
            elementary::detail::tiny_acos_pair(x.data(), out.data());
            if (x.size() == 3) out[2] = elementary::detail::tiny_acos(x[2]);
            return;
        }
    }
    avx2::short_unary<Op::acos>(x, out, fallback);
}
}  // namespace
#endif

template<Real T, bool LocalRepair>
std::size_t prefix(Op op, VectorView<T> a, VectorView<T> b, std::span<T> out,
                   Unary<T> fallback, Binary<T> binary) noexcept {
#if defined(RADIX_HAS_SVE) || defined(RADIX_HAS_NEON)
    (void)fallback; (void)binary;
    const auto path = select(op, sizeof(T)*8, out.size());
#ifdef RADIX_HAS_SVE
    if (path == Kernel::sve) return arm::sve<T>(op, a, b, {}, out);
#endif
#ifdef RADIX_HAS_NEON
    if (path == Kernel::neon) return arm::neon<T>(op, a, b, {}, out);
#endif
#elif defined(RADIX_HAS_AVX2)
    const auto path = select(op, sizeof(T) * 8, out.size(), a.size() == 1 || b.size() == 1);
#ifdef RADIX_HAS_AVX512
    if constexpr (std::same_as<T, float>) {
        if (path == Kernel::avx512) return avx512::float_prefix(op, a, out, fallback);
    }
#endif
#ifdef RADIX_HAS_FMA
    if constexpr (!LocalRepair) {
        if (path == Kernel::short_fma || path == Kernel::avx2_fma)
            return avx2::fused_prefix(op, a, b, out, fallback, binary);
    }
    if (path == Kernel::short_fma) {
        // Selection has already checked OS and FMA support. Publish the
        // native scalar table even if no lane needs repair on this call.
        namespace el = elementary::detail;
        if (&el::functions() != &el::native) el::selected.store(&el::native, std::memory_order_relaxed);
        short_prefix(op, a, out, fallback);
        return out.size();
    }
    if (path == Kernel::avx2_fma) {
        if constexpr (std::same_as<T, float>) {
            if (op == Op::log) {
                avx2::array_log(a, out, fallback);
                return out.size();
            }
        }
        return avx2::fused_prefix(op, a, b, out, fallback, binary);
    }
#endif
    if (path == Kernel::avx2) return avx2::prefix(op, a, b, out, fallback, binary);
#else
    (void)op; (void)a; (void)b; (void)out; (void)fallback; (void)binary;
#endif
    return 0;
}

template std::size_t prefix(Op, VectorView<float>, VectorView<float>, std::span<float>,
                            Unary<float>, Binary<float>) noexcept;
template std::size_t prefix(Op, VectorView<double>, VectorView<double>, std::span<double>,
                            Unary<double>, Binary<double>) noexcept;

template std::size_t prefix<float, true>(Op, VectorView<float>, VectorView<float>, std::span<float>,
                            Unary<float>, Binary<float>) noexcept;
template std::size_t prefix<double, true>(Op, VectorView<double>, VectorView<double>, std::span<double>,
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

#else
constinit std::atomic<const Functions*> selected{&native};
#endif

template<auto Member, class... Args>
float fallback_single(Args... args) noexcept {
    return static_cast<float>((functions().*Member)(args...));
}

template float fallback_single<&Functions::exp>(float) noexcept;
template float fallback_single<&Functions::expm1>(float) noexcept;
template float fallback_single<&Functions::exp2>(float) noexcept;
template float fallback_single<&Functions::log>(float) noexcept;
template float fallback_single<&Functions::log2>(float) noexcept;
template float fallback_single<&Functions::log10>(float) noexcept;
template float fallback_single<&Functions::log1p>(float) noexcept;
template float fallback_single<&Functions::sin>(float) noexcept;
template float fallback_single<&Functions::cos>(float) noexcept;
template float fallback_single<&Functions::tan>(float) noexcept;
template float fallback_single<&Functions::asin>(float) noexcept;
template float fallback_single<&Functions::acos>(float) noexcept;
template float fallback_single<&Functions::atan>(float) noexcept;
template float fallback_single<&Functions::pow>(float, float) noexcept;
template float fallback_single<&Functions::atan2>(float, float) noexcept;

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
