#pragma once

#include <radix/core/types.hpp>

namespace radix::backend::scalar {

template<Real T, class Fn>
void tail(VectorView<T> x, std::span<T> out, std::size_t i, Fn op) {
    for (; i < out.size(); ++i) out[i] = op(x[i]);
}

template<Real T, class Fn>
void tail(VectorView<T> x, VectorView<T> y, std::span<T> out, std::size_t i, Fn op) {
    if (x.size() == 1) {
        for (; i < out.size(); ++i) out[i] = op(x[0], y[i]);
    } else if (y.size() == 1) {
        for (; i < out.size(); ++i) out[i] = op(x[i], y[0]);
    } else {
        for (; i < out.size(); ++i) out[i] = op(x[i], y[i]);
    }
}

}  // namespace radix::backend::scalar
