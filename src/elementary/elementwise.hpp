#pragma once

#include "backend/scalar/elementwise.hpp"
#include "kernels/dispatch.hpp"

namespace radix::elementary::detail {

using backend::Op;

#ifdef RADIX_HAS_FMA
bool resolve_native() noexcept;
double tiny_acos(double x) noexcept;
void tiny_acos_pair(const double* x, double* out) noexcept;
#endif

template<Op Kernel, Real T, class Fn>
Buffer<T> map(VectorView<T> x, Fn op) {
#ifdef RADIX_HAS_FMA
    if constexpr ((Kernel == Op::log && std::same_as<T, double>) || Kernel == Op::acos || Kernel == Op::atan) {
        if (x.size() >= 4 && x.size() <= backend::avx2::short_limit && backend::fma_enabled())
            return backend::avx2::short_unary<Kernel>(x, +op);
    }
#endif
    return backend::scalar::map<Kernel, backend::prefix<T>>(x, op);
}

template<Op Kernel, Real T, class Fn>
Buffer<T> map(VectorView<T> x, VectorView<T> y, Fn op) {
    return backend::scalar::map<Kernel, backend::prefix<T>>(x, y, op);
}

}  // namespace radix::elementary::detail
