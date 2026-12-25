#pragma once

#include <radix/core/types.hpp>

namespace radix::tensor::avx2 {

template<Real T>
T extreme(VectorView<T> row, bool maximum) noexcept;

}  // namespace radix::tensor::avx2
