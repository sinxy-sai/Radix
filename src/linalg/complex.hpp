#pragma once

#include <radix/linalg/products.hpp>
#include "core/numeric/accumulator.hpp"

namespace radix::linalg::detail {

template <ComplexScalar T> void complex_product(MatrixView<T> a, MatrixView<T> b, std::span<T> out);

template <ComplexScalar T, class X, class Y> T complex_terms(std::size_t n, X x, Y y, bool conjugate) {
    using R = typename T::value_type;
    const auto count = memory::checked_product(n, 2);
    numeric::Accumulator<R> real, imag;
    for (std::size_t i = 0; i < n; ++i) {
        const auto a = x(i), b = y(i);
        const auto v = conjugate ? -a.imag() : a.imag();
        real.product(a.real(), b.real());
        real.product(-v, b.imag());
        imag.product(a.real(), b.imag());
        imag.product(v, b.real());
    }
    const auto re = real.finish(count, [&](std::size_t i) {
        const auto a = x(i / 2), b = y(i / 2);
        return i % 2 ? std::pair{conjugate ? a.imag() : -a.imag(), b.imag()} : std::pair{a.real(), b.real()};
    });
    const auto im = imag.finish(count, [&](std::size_t i) {
        const auto a = x(i / 2), b = y(i / 2);
        return i % 2 ? std::pair{conjugate ? -a.imag() : a.imag(), b.real()} : std::pair{a.real(), b.imag()};
    });
    return {re, im};
}

template <ComplexScalar T>
T complex_inner(const T* a, std::ptrdiff_t sa, const T* b, std::ptrdiff_t sb, std::size_t n, bool conjugate) {
    if (!n) return T{};
    if (!sa && !sb) {
        (void)memory::checked_product(n, 2);
        using R = typename T::value_type;
        const auto v = conjugate ? -a->imag() : a->imag();
        numeric::ExactSum<R> real, imag;
        real.repeat(a->real(), b->real(), n);
        real.repeat(-v, b->imag(), n);
        imag.repeat(a->real(), b->imag(), n);
        imag.repeat(v, b->real(), n);
        return {real.rounded(), imag.rounded()};
    }
    return complex_terms<T>(
        n, [&](std::ptrdiff_t i) { return a[i * sa]; }, [&](std::ptrdiff_t i) { return b[i * sb]; },
        conjugate);
}

} // namespace radix::linalg::detail
