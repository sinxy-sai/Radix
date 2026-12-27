#pragma once

#include "extended.hpp"
#include "hyperbolic.hpp"
#include "power.hpp"
#include "angles.hpp"
#include "../single/avx2.hpp"
#include "../single/log256.hpp"

namespace radix::backend::avx2 {

template<class Ops>
std::size_t paired_sincos(VectorView<float> x, std::span<float> sine, std::span<float> cosine,
                          Unary<float> sin_fn, Unary<float> cos_fn) noexcept {
    return math::float_sincos<Float4<Ops>>(x, sine, cosine, sin_fn, cos_fn);
}

template<Op Kernel, class Ops, Real T>
std::size_t group_prefix(VectorView<T> a, VectorView<T> b, std::span<T> out,
                        Unary<T> unary, Binary<T> binary) noexcept {
    constexpr bool two_inputs = Kernel == Op::pow || Kernel == Op::atan2 || Kernel == Op::hypot;
    const auto end = out.size() / 4 * 4;
    for (std::size_t i = 0; i < end; i += 4) {
        D4 x = load_group<two_inputs>(a, i), y = 0., result = 0.;
        if constexpr (two_inputs) y = load_group<true>(b, i);
        unsigned retry;
        if constexpr (Ops::fused && Kernel == Op::log && std::same_as<T, float>)
            retry = float_log<Ops>(a.data() + i, out.data() + i);
        else if constexpr (math::hyperbolic<Kernel>)
            retry = hyperbolic<Kernel, Ops, T>(x, result);
        else if constexpr (Kernel == Op::hypot)
            retry = hypotenuse<Ops, T>(x, y, result);
        else if constexpr (Kernel == Op::cbrt)
            retry = cube_root<Ops, T>(x, result);
        else if constexpr (Kernel == Op::sin || Kernel == Op::cos || Kernel == Op::tan ||
                           Kernel == Op::sinpi || Kernel == Op::cospi)
            retry = circular<Kernel, Ops>(x, result);
        else if constexpr (Ops::fused && Kernel == Op::acos)
            retry = fused_acos<Ops>(x, result);
        else if constexpr (Kernel == Op::asin || Kernel == Op::acos)
            retry = inverse<Kernel, Ops>(x, result);
        else if constexpr (Ops::fused && Kernel == Op::atan)
            retry = grid_atan<Ops>(x, result);
        else if constexpr (Kernel == Op::atan || Kernel == Op::atan2)
            retry = angle<Kernel, Ops>(x, Kernel == Op::atan ? D4{1.} : y, result);
        else if constexpr (Ops::fused && (Kernel == Op::log || Kernel == Op::log2 || Kernel == Op::log10)) {
            retry = grid_log<Kernel, Ops>(x, result, a.data() + i);
        } else if constexpr (Ops::fused)
            retry = grid_prefix<Kernel, Ops>(x, y, result);
        else if constexpr (Kernel == Op::exp || Kernel == Op::exp2 || Kernel == Op::expm1)
            retry = exponential<Kernel, Ops>(x, result) ? 0 : 15;
        else
            retry = logarithmic<Kernel, Ops>(x, y, result) ? 0 : 15;
        if constexpr (std::same_as<T, double>) {
            _mm256_storeu_pd(out.data() + i, result.v);
        } else if constexpr (!(Ops::fused && Kernel == Op::log)) {
            _mm_storeu_ps(out.data() + i, _mm256_cvtpd_ps(result.v));
        }
        while (retry) {
            const auto j = i + std::countr_zero(retry);
            if constexpr (two_inputs)
                out[j] = binary(a[a.size() == 1 ? 0 : j], b[b.size() == 1 ? 0 : j]);
            else out[j] = unary(a[j]);
            retry &= retry-1;
        }
    }
    return end;
}

template<Op Kernel, class Ops, Real T>
std::size_t math_prefix(VectorView<T> a, VectorView<T> b, std::span<T> out,
                        Unary<T> unary, Binary<T> binary) noexcept {
    if constexpr (std::same_as<T, float> &&
                  (math::exp_family<Kernel> || math::inverse_family<Kernel> || math::circle_family<Kernel> ||
                   Kernel == Op::pow ||
                   (math::log_family<Kernel> && !(Ops::fused && Kernel == Op::log)))) {
        return math::float_batch<Kernel, Float4<Ops>>(a, b, out, unary, binary);
    } else {
        return group_prefix<Kernel, Ops>(a, b, out, unary, binary);
    }
}

template<class Ops, Real T>
std::size_t elementary_prefix(Op op, VectorView<T> a, VectorView<T> b, std::span<T> out,
                              Unary<T> fallback, Binary<T> binary) noexcept {
    switch (op) {
        case Op::sin: return math_prefix<Op::sin, Ops>(a, b, out, fallback, binary);
        case Op::cos: return math_prefix<Op::cos, Ops>(a, b, out, fallback, binary);
        case Op::sinpi: return math_prefix<Op::sinpi, Ops>(a, b, out, fallback, binary);
        case Op::cospi: return math_prefix<Op::cospi, Ops>(a, b, out, fallback, binary);
        case Op::tan: return math_prefix<Op::tan, Ops>(a, b, out, fallback, binary);
        case Op::asin: return math_prefix<Op::asin, Ops>(a, b, out, fallback, binary);
        case Op::acos: return math_prefix<Op::acos, Ops>(a, b, out, fallback, binary);
        case Op::atan: return math_prefix<Op::atan, Ops>(a, b, out, fallback, binary);
        case Op::atan2: return math_prefix<Op::atan2, Ops>(a, b, out, fallback, binary);
        case Op::exp: return math_prefix<Op::exp, Ops>(a, b, out, fallback, binary);
        case Op::expm1: return math_prefix<Op::expm1, Ops>(a, b, out, fallback, binary);
        case Op::exp2: return math_prefix<Op::exp2, Ops>(a, b, out, fallback, binary);
        case Op::log: return math_prefix<Op::log, Ops>(a, b, out, fallback, binary);
        case Op::log2: return math_prefix<Op::log2, Ops>(a, b, out, fallback, binary);
        case Op::log10: return math_prefix<Op::log10, Ops>(a, b, out, fallback, binary);
        case Op::log1p: return math_prefix<Op::log1p, Ops>(a, b, out, fallback, binary);
        case Op::pow: return math_prefix<Op::pow, Ops>(a, b, out, fallback, binary);
        case Op::hypot: return math_prefix<Op::hypot, Ops>(a, b, out, fallback, binary);
        case Op::sinh: return math_prefix<Op::sinh, Ops>(a, b, out, fallback, binary);
        case Op::cosh: return math_prefix<Op::cosh, Ops>(a, b, out, fallback, binary);
        case Op::tanh: return math_prefix<Op::tanh, Ops>(a, b, out, fallback, binary);
        case Op::asinh: return math_prefix<Op::asinh, Ops>(a, b, out, fallback, binary);
        case Op::acosh: return math_prefix<Op::acosh, Ops>(a, b, out, fallback, binary);
        case Op::atanh: return math_prefix<Op::atanh, Ops>(a, b, out, fallback, binary);
        case Op::cbrt: return math_prefix<Op::cbrt, Ops>(a, b, out, fallback, binary);
        default: return 0;
    }
}

}  // namespace radix::backend::avx2
