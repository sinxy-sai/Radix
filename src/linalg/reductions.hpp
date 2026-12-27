#pragma once

#include <radix/core/workspace.hpp>
#include <radix/core/reduction.hpp>
#include <radix/linalg/products.hpp>
#include "core/numeric/squares.hpp"

namespace radix::linalg::detail {

template <Reduction Op, Real T, class Load> T reduce_values(std::size_t n, const Load& load) {
    if constexpr (Op == Reduction::norm) return numeric::norm<T>(n, load);
    numeric::Accumulator<T> acc;
    for (std::size_t i = 0; i < n; ++i) acc.add(load(i));
    if constexpr (Op == Reduction::mean) return acc.finish_mean(n, load);
    return acc.finish(n, [&](std::size_t i) { return std::pair{load(i), T{1}}; });
}

template <Scalar T>
VectorView<T> gather(const T* src, std::ptrdiff_t step, std::size_t n, memory::Workspace& scratch) {
    if (step == 1) return {src, n};
    auto data = scratch.get<T>(n);
    for (std::size_t i = 0; i < n; ++i) data[i] = src[static_cast<std::ptrdiff_t>(i) * step];
    return data;
}

// Signed vector reductions shared by the linalg and axis-reduction APIs.
// The exact scalar result is order independent, so reversing a dense vector
// needs no gather. Repeated strides use only the count and a single term.
template <Reduction Op, Real T> T reduce_linear(const T* src, std::ptrdiff_t step, std::size_t n) {
    if (!n) return Op == Reduction::mean ? std::numeric_limits<T>::quiet_NaN() : T{};
    if (!step) {
        if constexpr (Op == Reduction::mean) return T{} + *src;
        numeric::ExactSum<T> total;
        total.repeat(*src, Op == Reduction::norm ? *src : T{1}, n);
        if constexpr (Op == Reduction::norm)
            return total.root();
        else
            return total.rounded();
    }
    if (step == -1) {
        src -= n - 1;
        step = 1;
    }
    const auto dense = [](VectorView<T> row) {
        if constexpr (Op == Reduction::norm)
            return linalg::norm(row);
        else if constexpr (Op == Reduction::mean)
            return linalg::mean(row);
        else
            return linalg::sum(row);
    };
    if (step == 1) return dense({src, n});
    if (n >= 64 && n <= 32768) {
        memory::Workspace scratch;
        return dense(gather(src, step, n, scratch));
    }
    return reduce_values<Op, T>(n, [&](std::ptrdiff_t i) { return src[i * step]; });
}

} // namespace radix::linalg::detail
