#pragma once

#include <radix/core/types.hpp>
#include <vector>

namespace radix::elementary {

// Round to nearest. Negative inputs yield NaN, signed zero is preserved.
template<Real T> [[nodiscard]] T sqrt(T x) noexcept;
template<Real T> [[nodiscard]] std::vector<T> sqrt(VectorView<T> x);

}  // namespace radix::elementary
