#include "check.hpp"
#include <radix/linalg/factorization.hpp>
#include <radix/linalg/products.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <random>
#include <utility>

namespace {
using namespace radix;
namespace la = radix::linalg;

template <Real T> void test_api() {
    std::array<T, 8> raw{0, 2, 1, -1, 3, 4, 2, -3};
    const MatrixView<T> a(raw, 3, 2, 3);
    expect_error<ShapeError>([&] { (void)la::lu_factor(a); }, "rectangular shape");
    const MatrixView<T> b(raw, 2, 2, 3);
    const auto f = la::lu_factor(b);
    check(!f.singular() && f.size() == 2 && f.det() == 2, "pivot sign");
    check(f.permutation()[0] == 1 && f.permutation()[1] == 0, "permutation");
    check(f.lower()(0, 0) == 1 && f.upper()(1, 1) == 2, "factor extraction");
    const T rhs[]{6, 8};
    auto x = f.solve(VectorView<T>{rhs});
    check(x[0] == 1 && x[1] == 3, "vector solve");
    auto y = la::solve<T>(b, rhs);
    check(y[0] == x[0] && y[1] == x[1], "one shot solve");
    const auto copy = f;
    const T nan = std::numeric_limits<T>::quiet_NaN();
    const T padded[]{6, 12, 0, 6, nan, 8, 16, 0, 8};
    auto columns = copy.solve(MatrixView<T>(padded, 2, 4, 5));
    const T expected_x[]{1, 2, 0, 1, 3, 6, 0, 3};
    check(std::equal(columns.span().begin(), columns.span().end(), expected_x),
          "ignore padding during validation and residual correction");
    raw.fill(0);
    const auto inv = copy.template inverse<T>();
    check(inv(0, 0) == T(1.5) && inv(1, 0) == T(.5) && inv(0, 1) == -1 && inv(1, 1) == 0,
          "independent factor lifetime");
    const auto singular = la::lu_factor(b);
    check(singular.singular() && singular.det() == 0 && singular.slogdet().first == 0, "zero determinant");
    expect_error<la::LinAlgError>([&] { (void)singular.solve(VectorView<T>{rhs}); }, "singular vector solve");
    expect_error<ShapeError>([&] { (void)f.solve(VectorView<T>{}); }, "rhs length");

    const auto empty = MatrixView<T>({}, 0, 0);
    check(la::det(empty) == 1 && la::slogdet(empty) == std::pair{1, 0.}, "empty determinant");
    check(la::solve(empty, MatrixView<T>({}, 0, 5)).cols() == 5, "empty rhs");
    check(la::solve<T>(empty, VectorView<T>{}).empty(), "empty vector");
    check(la::inv(empty).rows() == 0 && la::cholesky(empty).cols() == 0, "empty factors");

    const T spd[]{4, 12, -16, 12, 37, -43, -16, -43, 98};
    const auto l = la::cholesky(MatrixView<T>(spd, 3, 3));
    const T expected[]{2, 0, 0, 6, 1, 0, -8, 5, 3};
    check(std::equal(l.span().begin(), l.span().end(), expected), "Cholesky reconstruction");
    constexpr std::size_t width = 19, pitch = 23;
    std::array<T, width * pitch> storage;
    storage.fill(nan);
    for (std::size_t i = 0; i < width; ++i)
        for (std::size_t j = 0; j < width; ++j) storage[i * pitch + j] = T(1 + (i == j && i != 0));
    const MatrixView<T> view(storage, width, width, pitch);
    const auto lower = la::cholesky(view);
    for (std::size_t i = 0; i < width; ++i)
        for (std::size_t j = 0; j < width; ++j)
            check(lower(i, j) == T(i == j || j == 0), "Cholesky ignores nonfinite row padding");
    storage[14 * pitch + 2] = T(0);
    expect_error<la::LinAlgError>([&] { (void)la::cholesky(view); }, "asymmetric off-diagonal tile");
    storage[14 * pitch + 2] = nan;
    expect_error<std::invalid_argument>([&] { (void)la::cholesky(view); }, "nonfinite off-diagonal tile");

    const T bad[]{2, 3, 3, 1};
    expect_error<la::LinAlgError>([&] { (void)la::cholesky(MatrixView<T>(bad, 2, 2)); }, "indefinite");
}

void extreme_substitution() {
    constexpr double a[]{0x1p-1024, 0x1p-1024, 0x1p-1024, -0x1p-1024};
    const auto lu = la::lu_factor(MatrixView<double>(a, 2, 2));
    const auto x = lu.inverse<double>();
    check(x(0, 0) == 0x1p1023 && x(0, 1) == 0x1p1023 && x(1, 0) == 0x1p1023 && x(1, 1) == -0x1p1023,
          "finite inverse after row scaling");
    constexpr double rhs[]{0., 1., 99., 1., 0.};
    const auto y = lu.solve(MatrixView<double>(rhs, 2, 2, 3));
    check(y(1, 0) == -0x1p1023 && y(1, 1) == 0x1p1023, "extended solve with padded RHS");
    constexpr double large[]{0., 2.};
    expect_error<la::LinAlgError>([&] { (void)lu.solve(VectorView<double>{large}); }, "solution overflow");
}

void tridiagonal_rhs() {
    constexpr std::size_t n = 29, cols = 71, stride = cols + 3;
    Matrix<double> a(n, n);
    std::array<double, n * stride> storage;
    storage.fill(std::numeric_limits<double>::quiet_NaN());
    const auto entry = [](std::size_t i, std::size_t j) {
        return static_cast<int>((17 * i + 3 * j) % 41) - 20;
    };
    for (std::size_t i = 0; i < n; ++i) {
        const auto s = i % 2 ? 0x1p180 : 0x1p-180;
        a(i, i) = 8 * s;
        if (i) a(i, i - 1) = -s;
        if (i + 1 < n) a(i, i + 1) = 2 * s;
        for (std::size_t j = 0; j < cols; ++j) {
            auto b = 8 * entry(i, j);
            if (i) b -= entry(i - 1, j);
            if (i + 1 < n) b += 2 * entry(i + 1, j);
            storage[i * stride + j] = b * s;
        }
    }
    const auto f = la::lu_factor(a.view());
    const auto x = f.solve(MatrixView<double>(storage, n, cols, stride));
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < cols; ++j)
            check(x(i, j) == entry(i, j), "tridiagonal solve with padding and row scaling");
    const auto lower = f.lower(), upper = f.upper();
    const auto product = la::matmul(lower.view(), upper.view());
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j) {
            const auto value = a(f.permutation()[i], j);
            check(std::abs(product(i, j) - value) <= 1e-15 * std::abs(value), "scaled factors");
        }
}

void panels(std::size_t n) {
    std::mt19937 rng(47);
    Matrix<double> a(n, n), b(n, 3);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) a(i, j) = (static_cast<int>(rng() % 33) - 16) / 32.0;
        a(i, n - 1 - i) += static_cast<double>(n);
        for (std::size_t j = 0; j < 3; ++j) b(i, j) = static_cast<double>(rng() % 41) - 20;
    }
    const auto lu = la::lu_factor(a.view());
    const auto x = lu.solve(b.view());
    const auto ax = la::matmul(a.view(), x.view());
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < 3; ++j)
            check(std::abs(ax(i, j) - b(i, j)) <= 1e-13, "matrix solve at panel boundary");
    const auto l = lu.lower(), u = lu.upper();
    const auto product = la::matmul(l.view(), u.view());
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j)
            check(std::abs(product(i, j) - a(lu.permutation()[i], j)) <= 1e-12, "panel permutation");
}
} // namespace

int main() {
    test_api<float>();
    test_api<double>();
    extreme_substitution();
    tridiagonal_rhs();
    for (const auto n : {1, 3, 4, 8, 31, 32, 33, 63, 64, 65, 99, 128}) panels(n);
    const double extremes[] = {0x1p900, 0, 0, 0, 0, 0x1p900, 0, 0, 0, 0, 0x1p-900, 0, 0, 0, 0, -0x1p-900};
    const radix::MatrixView<double> d(extremes, 4, 4);
    check(la::det(d) == -1 && la::slogdet(d) == std::pair{-1, 0.}, "scaled determinant");
    const double tiny = std::numeric_limits<double>::denorm_min();
    const double values[]{tiny};
    check(la::solve<double>({values, 1, 1}, values)[0] == 1, "smallest pivot");
    radix::Matrix<double> diagonal(71, 71);
    for (std::size_t i = 0; i < 71; ++i) diagonal(i, i) = i % 2 ? 0x1p800 : 0x1p-800;
    const auto id = la::solve(diagonal.view(), diagonal.view());
    const auto inv = la::inv(diagonal.view());
    const auto chol = la::cholesky(diagonal.view());
    for (std::size_t i = 0; i < 71; ++i)
        for (std::size_t j = 0; j < 71; ++j) {
            check(id(i, j) == (i == j ? 1. : 0.), "diagonal solve");
            check(inv(i, j) == (i == j ? 1 / diagonal(i, i) : 0), "diagonal inverse");
            check(chol(i, j) == std::sqrt(diagonal(i, j)), "diagonal Cholesky");
        }
}
