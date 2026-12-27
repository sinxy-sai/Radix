#pragma once

#include <radix/core/buffer.hpp>

namespace radix::arithmetic {

// Length-one inputs broadcast to the common length. Outputs must have
// exactly that length. Exact in-place updates are valid, partial aliases
// are rejected before writing.
template <Real T> [[nodiscard]] Buffer<T> abs(VectorView<T> x);
template <Real T> void abs_into(VectorView<T> x, std::span<T> out);
template <Real T> [[nodiscard]] Buffer<T> trunc(VectorView<T> x);
template <Real T> void trunc_into(VectorView<T> x, std::span<T> out);
template <Real T> [[nodiscard]] Buffer<T> floor(VectorView<T> x);
template <Real T> void floor_into(VectorView<T> x, std::span<T> out);
template <Real T> [[nodiscard]] Buffer<T> ceil(VectorView<T> x);
template <Real T> void ceil_into(VectorView<T> x, std::span<T> out);
template <Real T> [[nodiscard]] Buffer<T> round(VectorView<T> x);
template <Real T> void round_into(VectorView<T> x, std::span<T> out);
template <Real T> [[nodiscard]] Buffer<T> negate(VectorView<T> x);
template <Real T> void negate_into(VectorView<T> x, std::span<T> out);
template <Real T> [[nodiscard]] Buffer<T> rint(VectorView<T> x);
template <Real T> void rint_into(VectorView<T> x, std::span<T> out);

template <Real T> [[nodiscard]] Buffer<T> add(VectorView<T> x, VectorView<T> y);
template <Real T> void add_into(VectorView<T> x, VectorView<T> y, std::span<T> out);
template <Real T> [[nodiscard]] Buffer<T> subtract(VectorView<T> x, VectorView<T> y);
template <Real T> void subtract_into(VectorView<T> x, VectorView<T> y, std::span<T> out);
template <Real T> [[nodiscard]] Buffer<T> multiply(VectorView<T> x, VectorView<T> y);
template <Real T> void multiply_into(VectorView<T> x, VectorView<T> y, std::span<T> out);
template <Real T> [[nodiscard]] Buffer<T> divide(VectorView<T> x, VectorView<T> y);
template <Real T> void divide_into(VectorView<T> x, VectorView<T> y, std::span<T> out);
template <Real T> [[nodiscard]] Buffer<T> fmod(VectorView<T> x, VectorView<T> y);
template <Real T> void fmod_into(VectorView<T> x, VectorView<T> y, std::span<T> out);
template <Real T> [[nodiscard]] Buffer<T> copysign(VectorView<T> x, VectorView<T> y);
template <Real T> void copysign_into(VectorView<T> x, VectorView<T> y, std::span<T> out);
template <Real T> [[nodiscard]] Buffer<T> minimum(VectorView<T> x, VectorView<T> y);
template <Real T> void minimum_into(VectorView<T> x, VectorView<T> y, std::span<T> out);
template <Real T> [[nodiscard]] Buffer<T> maximum(VectorView<T> x, VectorView<T> y);
template <Real T> void maximum_into(VectorView<T> x, VectorView<T> y, std::span<T> out);
template <Real T> [[nodiscard]] Buffer<T> fmin(VectorView<T> x, VectorView<T> y);
template <Real T> void fmin_into(VectorView<T> x, VectorView<T> y, std::span<T> out);
template <Real T> [[nodiscard]] Buffer<T> fmax(VectorView<T> x, VectorView<T> y);
template <Real T> void fmax_into(VectorView<T> x, VectorView<T> y, std::span<T> out);
template <Real T> [[nodiscard]] Buffer<T> nextafter(VectorView<T> x, VectorView<T> y);
template <Real T> void nextafter_into(VectorView<T> x, VectorView<T> y, std::span<T> out);
template <Real T> [[nodiscard]] Buffer<T> ieee_remainder(VectorView<T> x, VectorView<T> y);
template <Real T> void ieee_remainder_into(VectorView<T> x, VectorView<T> y, std::span<T> out);
template <Real T> [[nodiscard]] Buffer<T> floor_divide(VectorView<T> x, VectorView<T> y);
template <Real T> void floor_divide_into(VectorView<T> x, VectorView<T> y, std::span<T> out);
template <Real T> [[nodiscard]] Buffer<T> remainder(VectorView<T> x, VectorView<T> y);
template <Real T> void remainder_into(VectorView<T> x, VectorView<T> y, std::span<T> out);

template <Real T> [[nodiscard]] Buffer<T> multiply_add(VectorView<T> x, VectorView<T> y, VectorView<T> z);
template <Real T> void multiply_add_into(VectorView<T> x, VectorView<T> y, VectorView<T> z, std::span<T> out);
template <Real T> [[nodiscard]] Buffer<T> fma(VectorView<T> x, VectorView<T> y, VectorView<T> z);
template <Real T> void fma_into(VectorView<T> x, VectorView<T> y, VectorView<T> z, std::span<T> out);
template <Real T> [[nodiscard]] Buffer<T> clip(VectorView<T> x, VectorView<T> y, VectorView<T> z);
template <Real T> void clip_into(VectorView<T> x, VectorView<T> y, VectorView<T> z, std::span<T> out);

// Compute the floor quotient and remainder in one pass.
template <Real T> [[nodiscard]] std::pair<Buffer<T>, Buffer<T>> divmod(VectorView<T> x, VectorView<T> y);
template <Real T>
void divmod_into(VectorView<T> x, VectorView<T> y, std::span<T> quotient, std::span<T> remainder);

} // namespace radix::arithmetic
