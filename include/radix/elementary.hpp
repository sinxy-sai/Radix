#pragma once

#include <radix/core/buffer.hpp>

namespace radix::elementary {

// Round to nearest. Negative inputs yield NaN, signed zero is preserved.
template<Real T> [[nodiscard]] T sqrt(T x) noexcept;
template<Real T> [[nodiscard]] Buffer<T> sqrt(VectorView<T> x);

}  // namespace radix::elementary
