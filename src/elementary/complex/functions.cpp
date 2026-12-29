#include "operations.hpp"
#include <radix/elementary.hpp>
#include <radix/arithmetic.hpp>
#include "core/backend/complex.hpp"
#include "core/backend/simd/features.hpp"

#include <algorithm>
#include <array>

namespace radix::elementary {

namespace {

using detail::ComplexOp;
constexpr std::size_t tile = 256;

template <ComplexOp Op, ComplexScalar T>
void rotations(VectorView<T> x, std::span<T> out, std::span<T> second = {}) {
    backend::check_complex(x, out);
    if constexpr (Op == ComplexOp::sincos) {
        backend::check_complex(x, second);
        if (memory::overlaps(out, second)) throw ShapeError("sincos outputs overlap");
    }
    backend::complex_blocks(x.size(), 4096, [&](std::size_t first, std::size_t count) {
        const auto end = first + count;
        std::size_t base = first;
#ifdef RADIX_HAS_FMA
        if (count >= 4 && backend::use_fma())
            base += detail::rotation256<Op>(x.data() + first, out.data() + first,
                                            second.empty() ? nullptr : second.data() + first, count);
#endif
        for (auto i = base; i < end; ++i) {
            const auto v = detail::rotate<Op>(x[i]);
            out[i] = v.first;
            if constexpr (Op == ComplexOp::sincos) second[i] = v.second;
        }
    });
}

template <bool Angle, ComplexScalar T>
void polar_component(VectorView<T> x, std::span<typename T::value_type> out) {
    using R = typename T::value_type;
    backend::check_complex(x, out);
    backend::complex_blocks(x.size(), 8192, [&](std::size_t first, std::size_t count) {
        for (std::size_t j = 0; j < count; j += tile) {
            const auto n = std::min(tile, count - j);
            const auto src = x.subspan(first + j, n);
            const auto dst = out.subspan(first + j, n);
            alignas(64) R a[tile], b[tile];
            arithmetic::real_into<T>(src, {a, n});
            arithmetic::imag_into<T>(src, {b, n});
            if constexpr (Angle)
                atan2_into<R>({b, n}, {a, n}, dst);
            else
                hypot_into<R>({a, n}, {b, n}, dst);
        }
    });
}

} // namespace

template <ComplexScalar T> typename T::value_type magnitude(T x) noexcept {
    return elementary::hypot(x.real(), x.imag());
}
template <ComplexScalar T> typename T::value_type angle(T x) noexcept {
    return elementary::atan2(x.imag(), x.real());
}
template <ComplexScalar T> void magnitude_into(VectorView<T> x, std::span<typename T::value_type> out) {
    polar_component<false>(x, out);
}
template <ComplexScalar T> void angle_into(VectorView<T> x, std::span<typename T::value_type> out) {
    polar_component<true>(x, out);
}
RADIX_COMPONENT(magnitude);
RADIX_COMPONENT(angle);

#define RADIX_COMPLEX_ROTATION(name)                                                                         \
    template <ComplexScalar T> T name(T x) noexcept {                                                        \
        return detail::rotate<ComplexOp::name>(x).first;                                                     \
    }                                                                                                        \
    template <ComplexScalar T> void name##_into(VectorView<T> x, std::span<T> out) {                         \
        rotations<ComplexOp::name>(x, out);                                                                  \
    }                                                                                                        \
    RADIX_COMPLEX_UNARY(name)

RADIX_COMPLEX_ROTATION(exp);
RADIX_COMPLEX_ROTATION(exp2);
RADIX_COMPLEX_ROTATION(expm1);
RADIX_COMPLEX_ROTATION(sin);
RADIX_COMPLEX_ROTATION(cos);
RADIX_COMPLEX_ROTATION(sinh);
RADIX_COMPLEX_ROTATION(cosh);
RADIX_COMPLEX_ROTATION(tan);
RADIX_COMPLEX_ROTATION(tanh);
#undef RADIX_COMPLEX_ROTATION

template <ComplexScalar T> std::pair<T, T> sincos(T x) noexcept {
    return detail::rotate<ComplexOp::sincos>(x);
}
template <ComplexScalar T> void sincos_into(VectorView<T> x, std::span<T> s, std::span<T> c) {
    rotations<ComplexOp::sincos>(x, s, c);
}
template <ComplexScalar T> std::pair<Buffer<T>, Buffer<T>> sincos(VectorView<T> x) {
    Buffer<T> s(x.size()), c(x.size());
    sincos_into<T>(x, s.span(), c.span());
    return {std::move(s), std::move(c)};
}

#define RADIX_COMPLEX_PAIR(T)                                                                                \
    template std::pair<T, T> sincos(T) noexcept;                                                             \
    template void sincos_into(VectorView<T>, std::span<T>, std::span<T>);                                    \
    template std::pair<Buffer<T>, Buffer<T>> sincos(VectorView<T>)
RADIX_COMPLEX_PAIR(Complex<float>);
RADIX_COMPLEX_PAIR(Complex<double>);
#undef RADIX_COMPLEX_PAIR

} // namespace radix::elementary
