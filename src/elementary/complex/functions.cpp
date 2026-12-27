#include "values.hpp"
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
        if constexpr (std::same_as<T, Complex<double>>) {
#ifdef RADIX_HAS_FMA
            if (count >= 4 && backend::use_fma())
                base += detail::rotation256<Op>(x.data() + first, out.data() + first,
                                                second.empty() ? nullptr : second.data() + first, count);
#endif
        } else {
            constexpr bool swap = detail::imaginary_phase<Op>;
            for (; end - base >= 16; base += std::min(tile, end - base)) {
                const auto n = std::min(tile, end - base);
                alignas(64) double phase[tile], scale[tile], s[tile], c[tile], f[tile], g[tile];
                for (std::size_t i = 0; i < n; ++i) {
                    phase[i] = detail::phase_argument<Op>(x[base + i]);
                    scale[i] = swap ? x[base + i].real() : x[base + i].imag();
                }
                sincos_into<double>({phase, n}, {s, n}, {c, n});
                if constexpr (Op == ComplexOp::exp2)
                    exp2_into<double>({scale, n}, {f, n});
                else if constexpr (detail::exponential_rotation<Op>)
                    exp_into<double>({scale, n}, {f, n});
                else {
                    sinh_into<double>({scale, n}, {f, n});
                    cosh_into<double>({scale, n}, {g, n});
                }
                for (std::size_t i = 0; i < n; ++i) {
                    const auto v = detail::compose<Op>(x[base + i], s[i], c[i], f[i],
                                                       detail::exponential_rotation<Op> ? 0. : g[i]);
                    out[base + i] = v.first;
                    if constexpr (Op == ComplexOp::sincos) second[base + i] = v.second;
                }
            }
        }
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

template <ComplexScalar T> T pow(T x, T y) noexcept {
    return y == T{} ? T{1} : static_cast<T>(std::pow(Complex<double>(x), Complex<double>(y)));
}
template <ComplexScalar T> void pow_into(VectorView<T> x, VectorView<T> y, std::span<T> out) {
    backend::check_complex(x, y, out);
    backend::complex_blocks(out.size(), 2048, [&](std::size_t first, std::size_t count) {
        for (std::size_t i = first; i < first + count; ++i)
            out[i] = elementary::pow<T>(x[x.size() == 1 ? 0 : i], y[y.size() == 1 ? 0 : i]);
    });
}
RADIX_COMPLEX_BINARY(pow);

#define RADIX_COMPLEX_FUNCTION(name, expression)                                                             \
    template <ComplexScalar T> T name(T x) noexcept {                                                        \
        return expression;                                                                                   \
    }                                                                                                        \
    template <ComplexScalar T> void name##_into(VectorView<T> x, std::span<T> out) {                         \
        backend::check_complex(x, out);                                                                      \
        backend::complex_blocks(x.size(), 2048, [&](std::size_t first, std::size_t count) {                  \
            for (std::size_t i = first; i < first + count; ++i) out[i] = elementary::name<T>(x[i]);          \
        });                                                                                                  \
    }                                                                                                        \
    RADIX_COMPLEX_UNARY(name)

template <ComplexScalar T> T sqrt(T x) noexcept {
    return detail::complex_sqrt(x);
}
template <ComplexScalar T> void sqrt_into(VectorView<T> x, std::span<T> out) {
    backend::check_complex(x, out);
    backend::complex_blocks(x.size(), 4096, [&](std::size_t first, std::size_t count) {
        auto i = first;
#ifdef RADIX_HAS_FMA
        if (count >= 4 && backend::use_fma())
            i += detail::complex_sqrt256(x.data() + first, out.data() + first, count);
#endif
        for (; i < first + count; ++i) out[i] = detail::complex_sqrt(x[i]);
    });
}
RADIX_COMPLEX_UNARY(sqrt);

RADIX_COMPLEX_FUNCTION(asin, detail::wide_unary(x, [](auto z) { return std::asin(z); }));
RADIX_COMPLEX_FUNCTION(acos, detail::wide_unary(x, [](auto z) { return std::acos(z); }));
RADIX_COMPLEX_FUNCTION(atan, detail::wide_unary(x, [](auto z) { return std::atan(z); }));
RADIX_COMPLEX_FUNCTION(asinh, detail::wide_unary(x, [](auto z) { return std::asinh(z); }));
RADIX_COMPLEX_FUNCTION(acosh, detail::wide_unary(x, [](auto z) { return std::acosh(z); }));
RADIX_COMPLEX_FUNCTION(atanh, detail::wide_unary(x, [](auto z) { return std::atanh(z); }));
#undef RADIX_COMPLEX_FUNCTION
} // namespace radix::elementary
