#include <radix/linalg.hpp>
#include "check.hpp"

#include <cmath>
#include <limits>

namespace la = radix::linalg;

template <radix::Real T> void run() {
    constexpr auto eps = std::numeric_limits<T>::epsilon();
    const T values[]{1, 0, -20, 0, 2, -20, 1, 0, -20};
    const radix::MatrixView<T> a{values, 3, 2, 3};
    const auto [q, r] = la::qr(a);
    const auto [u, s, vt] = la::svd(a);
    const auto sv = la::svdvals(a);
    check(s.size() == 2 && s[0] == 2 && s[1] == std::sqrt(T{2}), "singular values");
    check(la::matrix_rank(a) == 2 && la::matrix_rank(a, .9) == 1, "relative rank cutoff");
    check(q.rows() == 3 && q.cols() == 2 && r.rows() == 2 && r.cols() == 2 && r(1, 0) == 0, "thin QR");
    for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t j = 0; j < 2; ++j) {
            const auto qr = q(i, 0) * r(0, j) + q(i, 1) * r(1, j);
            const auto usv = u(i, 0) * s[0] * vt(0, j) + u(i, 1) * s[1] * vt(1, j);
            check(std::abs(qr - a(i, j)) < 8 * eps && std::abs(usv - a(i, j)) < 8 * eps, "reconstruction");
            check(s[j] == sv[j], "singular values with and without vectors");
        }
    const T tri[]{2, 1, 0, 99, 1, 2, 1, 99, 0, 1, 2};
    const radix::MatrixView<T> sym{tri, 3, 3, 4};
    const auto [d, e] = la::eigh(sym);
    const auto eig = la::eigvalsh(sym);
    for (std::size_t j = 0; j < 3; ++j) {
        const T expected = 2 + (static_cast<T>(j) - 1) * std::sqrt(T(2));
        check(eig[j] == d[j] && std::abs(d[j] - expected) < 16 * eps, "symmetric eigenvalues");
        for (std::size_t i = 0; i < 3; ++i) {
            T v{};
            for (std::size_t k = 0; k < 3; ++k) v += sym(i, k) * e(k, j);
            check(std::abs(v - e(i, j) * eig[j]) < 16 * eps, "eigenvectors in columns");
        }
    }
    expect_error<radix::ShapeError>([&] { (void)la::eigh(a); }, "square eigensystem");
    const T v[]{1, 6, 3};
    const auto [x, residuals, rank, values_s] = la::lstsq<T>(a, v);
    check(rank == 2 && values_s[1] == s[1] && residuals.size() == 1 && x.size() == 2, "least squares shape");
    check(std::abs(x[0] - 2) < 4 * eps && x[1] == 3 && std::abs(residuals[0] - 2) < 4 * eps, "least squares");
    const auto b = la::lstsq(a, a);
    check(b.x.rows() == 2 && b.x.cols() == 2 && b.rank == 2 && b.residuals.size() == 2, "right-hand sides");
    const T row[]{3, 4}, target[]{5};
    const radix::MatrixView<T> wide(row, 1, 2);
    const auto y = la::lstsq<T>(wide, target);
    check(y.residuals.empty() && std::abs(y.x[0] - T(.6)) < 4 * eps && std::abs(y.x[1] - T(.8)) < 4 * eps,
          "minimum-norm solution");
    const auto inverse = la::pinv(wide);
    check(inverse.rows() == 2 && inverse.cols() == 1 && std::abs(inverse(0, 0) - T(.12)) < 4 * eps,
          "Moore-Penrose inverse");
    expect_error<radix::ShapeError>([&] { (void)la::lstsq<T>(a, target); }, "least squares row count");
    expect_error<std::invalid_argument>([&] { (void)la::matrix_rank(a, -1); }, "negative threshold");
    const T eps_row[]{1, 1, 1, 1 + eps};
    const radix::MatrixView<T> almost(eps_row, 2, 2);
    check(la::matrix_rank(almost, 0) == 2 && la::matrix_rank(almost) == 1, "one-ulp rank transition");
    const auto empty = la::svd(radix::MatrixView<T>({}, 2, 0));
    check(empty.u.rows() == 2 && empty.u.cols() == 0 && empty.s.empty() && !empty.vt.rows(),
          "empty spectrum");
}

int main() {
    run<float>();
    run<double>();
}
