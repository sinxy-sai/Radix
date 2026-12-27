#pragma once

#include <radix/core/buffer.hpp>

namespace radix::elementary {

// Length-one inputs broadcast to the common length. Outputs must have
// exactly that length. Exact in-place updates are valid, partial aliases
// are rejected before writing.
template <Real T> [[nodiscard]] Buffer<T> sqrt(VectorView<T> x);
template <Real T> void sqrt_into(VectorView<T> x, std::span<T> out);
template <Real T> [[nodiscard]] Buffer<T> exp(VectorView<T> x);
template <Real T> void exp_into(VectorView<T> x, std::span<T> out);
template <Real T> [[nodiscard]] Buffer<T> expm1(VectorView<T> x);
template <Real T> void expm1_into(VectorView<T> x, std::span<T> out);
template <Real T> [[nodiscard]] Buffer<T> exp2(VectorView<T> x);
template <Real T> void exp2_into(VectorView<T> x, std::span<T> out);
template <Real T> [[nodiscard]] Buffer<T> log(VectorView<T> x);
template <Real T> void log_into(VectorView<T> x, std::span<T> out);
template <Real T> [[nodiscard]] Buffer<T> log1p(VectorView<T> x);
template <Real T> void log1p_into(VectorView<T> x, std::span<T> out);
template <Real T> [[nodiscard]] Buffer<T> log2(VectorView<T> x);
template <Real T> void log2_into(VectorView<T> x, std::span<T> out);
template <Real T> [[nodiscard]] Buffer<T> log10(VectorView<T> x);
template <Real T> void log10_into(VectorView<T> x, std::span<T> out);
template <Real T> [[nodiscard]] Buffer<T> sin(VectorView<T> x);
template <Real T> void sin_into(VectorView<T> x, std::span<T> out);
template <Real T> [[nodiscard]] Buffer<T> cos(VectorView<T> x);
template <Real T> void cos_into(VectorView<T> x, std::span<T> out);
template <Real T> [[nodiscard]] Buffer<T> tan(VectorView<T> x);
template <Real T> void tan_into(VectorView<T> x, std::span<T> out);
template <Real T> [[nodiscard]] Buffer<T> asin(VectorView<T> x);
template <Real T> void asin_into(VectorView<T> x, std::span<T> out);
template <Real T> [[nodiscard]] Buffer<T> acos(VectorView<T> x);
template <Real T> void acos_into(VectorView<T> x, std::span<T> out);
template <Real T> [[nodiscard]] Buffer<T> atan(VectorView<T> x);
template <Real T> void atan_into(VectorView<T> x, std::span<T> out);
template <Real T> [[nodiscard]] Buffer<T> sinh(VectorView<T> x);
template <Real T> void sinh_into(VectorView<T> x, std::span<T> out);
template <Real T> [[nodiscard]] Buffer<T> cosh(VectorView<T> x);
template <Real T> void cosh_into(VectorView<T> x, std::span<T> out);
template <Real T> [[nodiscard]] Buffer<T> tanh(VectorView<T> x);
template <Real T> void tanh_into(VectorView<T> x, std::span<T> out);
template <Real T> [[nodiscard]] Buffer<T> asinh(VectorView<T> x);
template <Real T> void asinh_into(VectorView<T> x, std::span<T> out);
template <Real T> [[nodiscard]] Buffer<T> acosh(VectorView<T> x);
template <Real T> void acosh_into(VectorView<T> x, std::span<T> out);
template <Real T> [[nodiscard]] Buffer<T> atanh(VectorView<T> x);
template <Real T> void atanh_into(VectorView<T> x, std::span<T> out);
template <Real T> [[nodiscard]] Buffer<T> cbrt(VectorView<T> x);
template <Real T> void cbrt_into(VectorView<T> x, std::span<T> out);
template <Real T> [[nodiscard]] Buffer<T> sinpi(VectorView<T> x);
template <Real T> void sinpi_into(VectorView<T> x, std::span<T> out);
template <Real T> [[nodiscard]] Buffer<T> cospi(VectorView<T> x);
template <Real T> void cospi_into(VectorView<T> x, std::span<T> out);

template <Real T> [[nodiscard]] Buffer<T> pow(VectorView<T> x, VectorView<T> y);
template <Real T> void pow_into(VectorView<T> x, VectorView<T> y, std::span<T> out);
template <Real T> [[nodiscard]] Buffer<T> atan2(VectorView<T> y, VectorView<T> x);
template <Real T> void atan2_into(VectorView<T> y, VectorView<T> x, std::span<T> out);
template <Real T> [[nodiscard]] Buffer<T> hypot(VectorView<T> x, VectorView<T> y);
template <Real T> void hypot_into(VectorView<T> x, VectorView<T> y, std::span<T> out);

template <Real T> [[nodiscard]] Buffer<T> ldexp(VectorView<T> x, VectorView<std::int32_t> exponent);
template <Real T> void ldexp_into(VectorView<T> x, VectorView<std::int32_t> exponent, std::span<T> out);
template <Real T> [[nodiscard]] Buffer<T> scalbn(VectorView<T> x, VectorView<std::int32_t> exponent) {
    return ldexp(x, exponent);
}
template <Real T> void scalbn_into(VectorView<T> x, VectorView<std::int32_t> exponent, std::span<T> out) {
    ldexp_into(x, exponent, out);
}

// Destinations of a paired operation must be disjoint from each other.
template <Real T> [[nodiscard]] std::pair<Buffer<T>, Buffer<std::int32_t>> frexp(VectorView<T> x);
template <Real T> void frexp_into(VectorView<T> x, std::span<T> fraction, std::span<std::int32_t> exponent);
template <Real T> [[nodiscard]] std::pair<Buffer<T>, Buffer<T>> modf(VectorView<T> x);
template <Real T> void modf_into(VectorView<T> x, std::span<T> fraction, std::span<T> integral);
template <Real T> [[nodiscard]] std::pair<Buffer<T>, Buffer<T>> sincos(VectorView<T> x);
template <Real T> void sincos_into(VectorView<T> x, std::span<T> sine, std::span<T> cosine);

} // namespace radix::elementary
