#include "complex.hpp"
#include <radix/core/execution.hpp>
#include <radix/core/workspace.hpp>

#include <algorithm>
#include <cmath>

namespace radix::linalg {
namespace {

// C++ guarantees array-oriented access to std::complex<T> as adjacent
// real, imaginary components. No assumption about distinct allocations.
template <ComplexScalar T> VectorView<typename T::value_type> components(VectorView<T> x) {
    return {reinterpret_cast<const typename T::value_type*>(x.data()), memory::checked_product(2, x.size())};
}

template <ComplexScalar T> T vector_product(VectorView<T> a, VectorView<T> b, bool conjugate) {
    if (a.size() != b.size()) throw ShapeError("dot requires equal lengths");
    using R = typename T::value_type;
    const auto n = a.size();
    if (n < 48 || n > (4u << 20) / (2 * sizeof(R)))
        return detail::complex_inner(a.data(), 1, b.data(), 1, n, conjugate);
    const auto x = components(a);
    memory::Workspace scratch;
    auto pair = scratch.get<R>(2 * n);
    R real;
    if (conjugate) {
        real = dot<R>(x, components(b));
        if (a.data() == b.data() && std::isfinite(real)) return {real, R{}};
    } else {
        for (std::size_t i = 0; i < n; ++i) {
            pair[2 * i] = b[i].real();
            pair[2 * i + 1] = -b[i].imag();
        }
        real = dot<R>(x, pair);
    }
    for (std::size_t i = 0; i < n; ++i) {
        pair[2 * i] = b[i].imag();
        pair[2 * i + 1] = conjugate ? -b[i].real() : b[i].real();
    }
    return {real, dot<R>(x, pair)};
}

template <ComplexScalar T> void vector_column(MatrixView<T> a, MatrixView<T> b, std::span<T> dst) {
    using R = typename T::value_type;
    const auto m = a.rows(), k = a.cols();
    const MatrixView<R> left(components(a.storage()), m, 2 * k, 2 * a.row_stride());
    memory::Workspace values, partial;
    auto rhs = values.get<R>(2 * k);
    auto part = partial.get<R>(m);
    for (std::size_t i = 0; i < k; ++i) {
        rhs[2 * i] = b(i, 0).real();
        rhs[2 * i + 1] = -b(i, 0).imag();
    }
    matvec_into<R>(left, rhs, part);
    for (std::size_t i = 0; i < m; ++i) dst[i].real(part[i]);
    for (std::size_t i = 0; i < k; ++i) {
        rhs[2 * i] = b(i, 0).imag();
        rhs[2 * i + 1] = b(i, 0).real();
    }
    matvec_into<R>(left, rhs, part);
    for (std::size_t i = 0; i < m; ++i) dst[i].imag(part[i]);
}

// Expand only B. Multiplying [a b] by [[c d],[-d c]] gives both
// components, with a single final rounding per component. In particular
// this does not form four separately rounded matrix products.
template <ComplexScalar T> void expanded_product(MatrixView<T> a, MatrixView<T> b, std::span<T> dst) {
    using R = typename T::value_type;
    constexpr auto budget = (4u << 20) / sizeof(R);
    const auto m = a.rows(), k = a.cols(), n = b.cols();
    const auto width = std::min(n, budget / (4 * k) / 8 * 8);
    const auto height = width == n ? m : std::min(m, budget / (2 * width));
    const auto src = components(a.storage());
    std::span<R> out{reinterpret_cast<R*>(dst.data()), memory::checked_product(2, dst.size())};
    memory::Workspace right, partial;
    auto panel = right.get<R>(4 * k * width);
    if (width != n) partial.reserve(2 * height * width * sizeof(R));
    for (std::size_t j = 0; j < n; j += width) {
        const auto count = std::min(width, n - j);
        for (std::size_t p = 0; p < k; ++p) {
            const auto* row = b.row(p).data() + j;
            auto* first = panel.data() + 4 * p * count;
            auto* second = first + 2 * count;
            std::copy_n(reinterpret_cast<const R*>(row), 2 * count, first);
            for (std::size_t c = 0; c < count; ++c) {
                second[2 * c] = -row[c].imag();
                second[2 * c + 1] = row[c].real();
            }
        }
        const MatrixView<R> rhs(panel.first(4 * k * count), 2 * k, 2 * count);
        for (std::size_t i = 0; i < m; i += height) {
            const auto rows = std::min(height, m - i);
            const MatrixView<R> lhs(src.subspan(2 * i * a.row_stride()), rows, 2 * k, 2 * a.row_stride());
            if (count == n) {
                matmul_into<R>(lhs, rhs, out);
            } else {
                auto tile = partial.get<R>(2 * rows * count);
                matmul_into<R>(lhs, rhs, tile);
                for (std::size_t r = 0; r < rows; ++r)
                    std::copy_n(tile.data() + 2 * r * count, 2 * count, out.data() + 2 * ((i + r) * n + j));
            }
        }
    }
}
} // namespace

template <ComplexScalar T> T dot(VectorView<T> a, VectorView<T> b) {
    return vector_product(a, b, false);
}

template <ComplexScalar T> T vdot(VectorView<T> a, VectorView<T> b) {
    return vector_product(a, b, true);
}

namespace detail {
template <ComplexScalar T> void complex_product(MatrixView<T> a, MatrixView<T> b, std::span<T> out) {
    const auto m = a.rows(), n = b.cols(), k = a.cols();
    if (out.empty()) return;
    if (!k) return std::fill(out.begin(), out.end(), T{});
    if (m >= 4 && k >= 4 && k <= 8192) {
        if (n == 1) return vector_column(a, b, out);
        return expanded_product(a, b, out);
    }
    const auto grain = std::max<std::size_t>(1, 8192 / k);
    execution::parallel_for(m, out.size() / grain, [&](std::size_t i) {
        const auto row = a.row(i);
        for (std::size_t j = 0; j < n; ++j)
            out[i * n + j] = complex_terms<T>(
                k, [&](std::size_t p) { return row[p]; }, [&](std::size_t p) { return b(p, j); }, false);
    });
}
} // namespace detail

#define RADIX_COMPLEX(T)                                                                                     \
    template T dot(VectorView<T>, VectorView<T>);                                                            \
    template T vdot(VectorView<T>, VectorView<T>);                                                           \
    template void detail::complex_product(MatrixView<T>, MatrixView<T>, std::span<T>)
RADIX_COMPLEX(Complex<float>);
RADIX_COMPLEX(Complex<double>);
#undef RADIX_COMPLEX
} // namespace radix::linalg
