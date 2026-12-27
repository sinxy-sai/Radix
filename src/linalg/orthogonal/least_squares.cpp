#include "spectrum.hpp"

#include "core/numeric/accumulator.hpp"
#include <radix/linalg/factorization.hpp>
#include <radix/linalg/products.hpp>

namespace radix::linalg {
namespace {

Matrix<double> first_columns_transposed(MatrixView<double> a, std::size_t k) {
    auto result = detail::MatrixAccess::output<double>(k, a.rows());
    for (std::size_t i = 0; i < a.rows(); ++i)
        for (std::size_t j = 0; j < k; ++j) result(j, i) = a(i, j);
    return result;
}

// Finish V diag(1/s) Y. Keep the exponents through the last matrix
// product if a singular coordinate would overflow before cancellation.
// Scaling an entire column also keeps a zero coefficient times a large
// coordinate from turning an exact zero into NaN.
Matrix<double> combine(const detail::Spectrum& f, Matrix<double> y, Buffer<int> shifts) {
    const auto k = y.rows(), n = f.vt.cols();
    if (!k || !y.cols()) return Matrix<double>(n, y.cols());
    auto v = detail::MatrixAccess::output<double>(n, k);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < k; ++j) v(i, j) = f.vt(j, i);
    for (std::size_t j = 0; j < y.cols(); ++j) {
        int peak = -4096;
        for (std::size_t i = 0; i < k; ++i) {
            if (!y(i, j)) continue;
            const auto s = f.singular[i];
            const int e = std::ilogb(y(i, j)) - std::ilogb(s.value) - s.exponent + shifts[j];
            peak = std::max(peak, e);
        }
        const int final_shift = peak > 950 ? peak - 850 : (peak < -950 && peak > -4096 ? peak + 850 : 0);
        for (std::size_t i = 0; i < k; ++i) y(i, j) = f.singular[i].divide(y(i, j), shifts[j] - final_shift);
        shifts[j] = final_shift;
    }
    auto x = linalg::matmul(v.view(), y.view());
    for (std::size_t j = 0; j < y.cols(); ++j)
        if (shifts[j])
            for (std::size_t i = 0; i < n; ++i) x(i, j) = std::scalbn(x(i, j), shifts[j]);
    return x;
}

template <Real T> Buffer<T> residuals(MatrixView<T> a, MatrixView<T> x, MatrixView<T> b, std::size_t rank) {
    if (a.rows() <= a.cols() || rank != a.cols()) return {};
    Buffer<T> result(b.cols());
    Buffer<double> row(a.rows());
    for (std::size_t j = 0; j < b.cols(); ++j) {
        numeric::Accumulator<double> squares;
        for (std::size_t i = 0; i < a.rows(); ++i) {
            const auto terms = [&](std::size_t k) {
                if (k == a.cols()) return std::pair{-double(b(i, j)), 1.};
                return std::pair{double(a(i, k)), double(x(k, j))};
            };
            row[i] = numeric::products<double>(a.cols() + 1, terms);
            squares.product(row[i], row[i]);
        }
        result[j] = static_cast<T>(
            squares.finish(a.rows(), [&](std::size_t i) { return std::pair{row[i], row[i]}; }));
    }
    return result;
}

} // namespace

template <Real T> Matrix<T> pinv(MatrixView<T> a, std::optional<double> rcond) {
    const auto threshold = detail::cutoff(a, rcond);
    const auto f = detail::decompose(a, true);
    const auto k = f.rank(threshold);
    // No truncation: a square inverse is the Moore-Penrose inverse.
    // Preserve the exact weak-pivot fallback for ill-conditioned pairs.
    if (k == 2 && a.rows() == 2 && a.cols() == 2) return linalg::inv(a);
    auto projected = first_columns_transposed(f.u.view(), k);
    return detail::cast_result<T>(combine(f, std::move(projected), Buffer<int>(a.rows())));
}

template <Real T>
LeastSquaresResult<T, Matrix<T>> lstsq(MatrixView<T> a, MatrixView<T> b, std::optional<double> rcond) {
    if (a.rows() != b.rows()) throw ShapeError("least squares requires matching rows");
    const auto threshold = detail::cutoff(a, rcond);
    auto rhs = detail::copy_finite(b);
    Buffer<int> shifts(b.cols());
    for (std::size_t j = 0; j < b.cols(); ++j) {
        double peak = 0;
        for (std::size_t i = 0; i < b.rows(); ++i) peak = std::max(peak, std::abs(rhs(i, j)));
        if (!peak || (peak >= 0x1p-450 && peak <= 0x1p450)) continue;
        shifts[j] = std::ilogb(peak);
        for (std::size_t i = 0; i < b.rows(); ++i) rhs(i, j) = std::scalbn(rhs(i, j), -shifts[j]);
    }
    detail::SolveRequest request{rhs, threshold, a.rows() < a.cols(), {}};
    const auto f = detail::decompose(a, b.cols() != 0, &request);
    const auto k = f.rank(threshold);
    auto x = [&] {
        if (!b.cols()) return Matrix<T>(a.cols(), 0);
        if (k == 2 && a.rows() == 2 && a.cols() == 2) return linalg::solve(a, b);
        if (request.x) {
            auto& result = *request.x;
            for (std::size_t j = 0; j < result.cols(); ++j)
                if (shifts[j])
                    for (std::size_t i = 0; i < result.rows(); ++i)
                        result(i, j) = std::scalbn(result(i, j), shifts[j]);
            return detail::cast_result<T>(std::move(result));
        }
        auto ut = first_columns_transposed(f.u.view(), k);
        auto projected = linalg::matmul(ut.view(), rhs.view());
        return detail::cast_result<T>(combine(f, std::move(projected), std::move(shifts)));
    }();
    auto errors = residuals<T>(a, x.view(), b, k);
    return {std::move(x), std::move(errors), k, f.template values<T>()};
}

template <Real T>
LeastSquaresResult<T, Buffer<T>> lstsq(MatrixView<T> a, VectorView<T> b, std::optional<double> rcond) {
    auto result = linalg::lstsq(a, MatrixView<T>{b, b.size(), 1}, rcond);
    return {detail::MatrixAccess::take(std::move(result.x)), std::move(result.residuals), result.rank,
            std::move(result.singular_values)};
}

#define RADIX_LEAST_SQUARES(T)                                                                               \
    template Matrix<T> pinv(MatrixView<T>, std::optional<double>);                                           \
    template LeastSquaresResult<T, Matrix<T>> lstsq(MatrixView<T>, MatrixView<T>, std::optional<double>);    \
    template LeastSquaresResult<T, Buffer<T>> lstsq(MatrixView<T>, VectorView<T>, std::optional<double>)
RADIX_LEAST_SQUARES(float);
RADIX_LEAST_SQUARES(double);
#undef RADIX_LEAST_SQUARES

} // namespace radix::linalg
