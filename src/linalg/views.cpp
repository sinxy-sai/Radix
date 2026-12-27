#include <radix/linalg.hpp>
#include <radix/core/execution.hpp>
#include <radix/core/workspace.hpp>
#include "reductions.hpp"
#include "core/memory/array_access.hpp"
#include "complex.hpp"
#include "gemm/structured.hpp"
#include "core/backend/simd/features.hpp"

#include <algorithm>
#include <optional>

namespace radix::linalg {
namespace {

template <Real T> T inner(const T* x, std::ptrdiff_t sx, const T* y, std::ptrdiff_t sy, std::size_t n) {
    if (!n) return T{};
    if (!sx && !sy) {
        numeric::ExactSum<T> sum;
        sum.repeat(*x, *y, n);
        return sum.rounded();
    }
    if (sx == sy && sx == -1) {
        x -= n - 1;
        y -= n - 1;
        sx = sy = 1;
    }
    if (sx == 1 && sy == 1) return dot<T>(VectorView<T>{x, n}, VectorView<T>{y, n});
    if (n >= 64 && n <= 32768 && sx && sy) {
        memory::Workspace a, b;
        return dot<T>(detail::gather(x, sx, n, a), detail::gather(y, sy, n, b));
    }
    return numeric::products<T>(n, [&](std::ptrdiff_t i) { return std::pair{x[i * sx], y[i * sy]}; });
}

template <ComplexScalar T>
T inner(const T* x, std::ptrdiff_t sx, const T* y, std::ptrdiff_t sy, std::size_t n) {
    return detail::complex_inner(x, sx, y, sy, n, false);
}

// Positive padded rows are already legal kernel inputs. Pack only when
// reuse pays for the copy. Never expand a broadcast axis or allocate an
// unbounded workspace for a slice. Callers keep the scratch alive.
template <Scalar T>
std::optional<MatrixView<T>> rows(const ArrayView<const T>& a, std::size_t reuse,
                                  memory::Workspace& scratch) {
    const auto m = a.shape()[0], n = a.shape()[1];
    const auto sr = a.strides()[0], sc = a.strides()[1];
    if ((n == 1 || sc == 1) && (m == 1 || sr >= static_cast<std::ptrdiff_t>(n))) {
        const auto stride = m == 1 ? n : static_cast<std::size_t>(sr);
        return MatrixView<T>({a.data(), (m - 1) * stride + n}, m, n, stride);
    }
    constexpr auto budget = (4u << 20) / sizeof(T);
    if (reuse < 4 || a.size() < 16 || a.size() > budget || (!sr && m > 1) || (!sc && n > 1))
        return std::nullopt;
    auto data = scratch.get<T>(a.size());
    for (std::size_t i = 0; i < m; ++i) {
        const auto* src = a.data() + static_cast<std::ptrdiff_t>(i) * sr;
        for (std::size_t j = 0; j < n; ++j) data[i * n + j] = src[static_cast<std::ptrdiff_t>(j) * sc];
    }
    return MatrixView<T>(data, m, n);
}

template <Scalar T> void validate(const ArrayView<const T>& a, const ArrayView<const T>& b, bool vector) {
    if (a.rank() != 2 || b.rank() != (vector ? 1u : 2u) || a.shape()[1] != b.shape()[0])
        throw ShapeError("incompatible product dimensions");
}

template <Scalar T>
void product(const ArrayView<const T>& a, const ArrayView<const T>& b, bool vector, std::span<T> result) {
    const auto m = a.shape()[0], k = a.shape()[1], n = vector ? 1 : b.shape()[1];
    if (result.empty()) return;
    if (!k) return std::fill(result.begin(), result.end(), T{});

    const auto row_step = a.strides()[0], col_step = vector ? 0 : b.strides()[1];
    const auto unique_rows = row_step ? m : 1, unique_cols = col_step ? n : 1;
    if (unique_rows == m && unique_cols == n) {
#ifdef RADIX_HAS_FMA
        if constexpr (Real<T>) {
            if (!vector && k >= 4 && a.strides()[1] && b.strides()[0]) {
                const detail::Operand<T> lhs(a), rhs(b);
                if ((!lhs.contiguous_rows() || !rhs.contiguous_rows()) && backend::use_fma()) {
                    if (detail::structured::candidate(lhs, rhs) &&
                        detail::structured::product256(lhs, rhs, result))
                        return;
                    if (detail::narrow(lhs, rhs, result)) return;
                    if (m >= 4 && n >= 4 && detail::simd::gemm(lhs, rhs, result)) return;
                }
            }
        }
#endif
        memory::Workspace left, right;
        // Dense columns are already laid out for x^T A^T. Access them
        // directly instead of gathering a full column for each dot.
        if constexpr (Real<T>) {
            if (vector && row_step == 1 && m >= 8 && k >= 8 && k <= 16384 && b.strides()[0]) {
                if (auto t = rows(a.transpose(), 1, left)) {
                    vecmat_into<T>(detail::gather(b.data(), b.strides()[0], k, right), *t, result);
                    return;
                }
            }
        }
        if (auto x = rows(a, n, left)) {
            if (vector && (b.contiguous() || (m >= 2 && k <= 32768 && b.strides()[0]))) {
                matvec_into<T>(*x, detail::gather(b.data(), b.strides()[0], k, right), result);
                return;
            }
            if (!vector) {
                if (auto y = rows(b, m, right)) {
                    matmul_into<T>(*x, *y, result);
                    return;
                }
            }
        }
    }

    // Repeated rows/columns are identical products. Contract each just once,
    // retaining the original term order even for negative or zero strides.
    const auto grain = std::max<std::size_t>(1, 32768 / k);
    execution::parallel_for(unique_rows, unique_rows * unique_cols / grain, [&](std::size_t i) {
        const auto* x = a.data() + static_cast<std::ptrdiff_t>(i) * row_step;
        T* dst = result.data() + i * n;
        for (std::size_t j = 0; j < unique_cols; ++j) {
            const auto* y = b.data() + static_cast<std::ptrdiff_t>(j) * col_step;
            dst[j] = inner(x, a.strides()[1], y, b.strides()[0], k);
        }
        if (unique_cols != n) std::fill_n(dst + 1, n - 1, dst[0]);
    });
    if (unique_rows != m)
        for (std::size_t i = 1; i < m; ++i) std::copy_n(result.data(), n, result.data() + i * n);
}

template <Scalar T>
Array<T> allocate_product(const ArrayView<const T>& a, const ArrayView<const T>& b, bool vector) {
    validate(a, b, vector);
    Shape shape{a.shape()[0]};
    if (!vector) shape.push_back(b.shape()[1]);
    auto result = memory::detail::ArrayAccess::output<T>(std::move(shape));
    product(a, b, vector, result.span());
    return result;
}

template <Scalar T>
void product_into(const ArrayView<const T>& a, const ArrayView<const T>& b, bool vector, std::span<T> out) {
    validate(a, b, vector);
    if (out.size() != memory::checked_product(a.shape()[0], vector ? 1 : b.shape()[1]))
        throw ShapeError("incorrect product output length");
    if (memory::overlaps(a.storage(), out) || memory::overlaps(b.storage(), out))
        throw ShapeError("matrix product output overlaps input");
    product(a, b, vector, out);
}

template <Reduction Op, Real T> T reduction(const ArrayView<const T>& x) {
    const auto n = x.size();
    if (x.rank() == 1) return detail::reduce_linear<Op>(x.data(), x.strides()[0], n);
    if (x.contiguous()) return detail::reduce_linear<Op>(x.data(), 1, n);
    return detail::reduce_values<Op, T>(n, [&](std::size_t i) { return x.flat(i); });
}
} // namespace

template <Real T> T sum(const ArrayView<const T>& x) {
    return reduction<Reduction::sum>(x);
}

template <Real T> T mean(const ArrayView<const T>& x) {
    return reduction<Reduction::mean>(x);
}

template <Real T> T norm(const ArrayView<const T>& x) {
    return reduction<Reduction::norm>(x);
}

namespace {
template <Scalar T>
T logical_product(const ArrayView<const T>& a, const ArrayView<const T>& b, bool conjugate) {
    const auto n = a.size();
    if (n != b.size()) throw ShapeError("dot requires equal lengths");
    if (!n) return T{};
    if (a.contiguous() && b.contiguous()) {
        VectorView<T> x{a.data(), n}, y{b.data(), n};
        if constexpr (ComplexScalar<T>) {
            if (conjugate) return vdot<T>(x, y);
        }
        return dot<T>(x, y);
    }
    if (a.rank() == 1 && b.rank() == 1) {
        if constexpr (ComplexScalar<T>)
            return detail::complex_inner(a.data(), a.strides()[0], b.data(), b.strides()[0], n, conjugate);
        else
            return inner(a.data(), a.strides()[0], b.data(), b.strides()[0], n);
    }
    if constexpr (ComplexScalar<T>) {
        return detail::complex_terms<T>(
            n, [&](auto i) { return a.flat(i); }, [&](auto i) { return b.flat(i); }, conjugate);
    } else {
        return numeric::products<T>(n, [&](auto i) { return std::pair{a.flat(i), b.flat(i)}; });
    }
}
} // namespace

template <Scalar T> T dot(const ArrayView<const T>& a, const ArrayView<const T>& b) {
    return logical_product(a, b, false);
}

template <ComplexScalar T> T vdot(const ArrayView<const T>& a, const ArrayView<const T>& b) {
    return logical_product(a, b, true);
}

template <Scalar T> Array<T> matvec(const ArrayView<const T>& a, const ArrayView<const T>& b) {
    return allocate_product(a, b, true);
}
template <Scalar T> Array<T> vecmat(const ArrayView<const T>& x, const ArrayView<const T>& a) {
    if (x.rank() != 1 || a.rank() != 2 || x.shape()[0] != a.shape()[0])
        throw ShapeError("incompatible product dimensions");
    auto result = memory::detail::ArrayAccess::output<T>({a.shape()[1]});
    vecmat_into(x, a, result.span());
    return result;
}
template <Scalar T> Array<T> matmul(const ArrayView<const T>& a, const ArrayView<const T>& b) {
    return allocate_product(a, b, false);
}

template <Scalar T>
void matvec_into(const ArrayView<const T>& a, const ArrayView<const T>& b, std::span<T> out) {
    product_into(a, b, true, out);
}
template <Scalar T>
void vecmat_into(const ArrayView<const T>& x, const ArrayView<const T>& a, std::span<T> out) {
    if (x.rank() != 1 || a.rank() != 2 || x.shape()[0] != a.shape()[0])
        throw ShapeError("incompatible product dimensions");
    // Contiguous columns already match the matrix-vector kernel. Other
    // layouts use a one-row view of x without copying either input.
    if (a.strides()[0] == 1) return matvec_into<T>(a.transpose(), x, out);
    product_into(x.broadcast_to({1, x.shape()[0]}), a, false, out);
}

template <Scalar T>
void matmul_into(const ArrayView<const T>& a, const ArrayView<const T>& b, std::span<T> out) {
    product_into(a, b, false, out);
}

#define RADIX_VIEWS(T)                                                                                       \
    template void matvec_into(const ArrayView<const T>&, const ArrayView<const T>&, std::span<T>);           \
    template void vecmat_into(const ArrayView<const T>&, const ArrayView<const T>&, std::span<T>);           \
    template void matmul_into(const ArrayView<const T>&, const ArrayView<const T>&, std::span<T>);           \
    template T dot(const ArrayView<const T>&, const ArrayView<const T>&);                                    \
    template Array<T> matvec(const ArrayView<const T>&, const ArrayView<const T>&);                          \
    template Array<T> vecmat(const ArrayView<const T>&, const ArrayView<const T>&);                          \
    template Array<T> matmul(const ArrayView<const T>&, const ArrayView<const T>&)
RADIX_VIEWS(float);
RADIX_VIEWS(double);
RADIX_VIEWS(Complex<float>);
RADIX_VIEWS(Complex<double>);
#undef RADIX_VIEWS

template float sum(const ArrayView<const float>&);
template double sum(const ArrayView<const double>&);
template float mean(const ArrayView<const float>&);
template double mean(const ArrayView<const double>&);
template float norm(const ArrayView<const float>&);
template double norm(const ArrayView<const double>&);
template Complex<float> vdot(const ArrayView<const Complex<float>>&, const ArrayView<const Complex<float>>&);
template Complex<double> vdot(const ArrayView<const Complex<double>>&,
                              const ArrayView<const Complex<double>>&);
} // namespace radix::linalg
