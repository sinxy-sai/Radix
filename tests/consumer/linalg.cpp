#include <radix/linalg.hpp>

int main() {
    const double v[]{3, 4};
    const radix::MatrixView<double> row(v, 1, 2), col(v, 2, 1);
    const double values[]{4, 2, 2, 2};
    const radix::MatrixView<double> a(values, 2, 2);
    const auto factor = radix::linalg::lu_factor(a);
    const auto x = factor.solve<double>(v);
    if (factor.singular() || factor.det() != 4 || x[0] != -.5 || x[1] != 2.5) return 2;
    const auto lower = radix::linalg::cholesky(a);
    if (lower(0, 0) != 2 || lower(1, 1) != 1) return 3;
    double out[2];
    radix::linalg::matvec_into<double>(a, x.span(), out);
    if (out[0] != v[0] || out[1] != v[1]) return 4;
    const auto [u, s, vt] = radix::linalg::svd(row);
    const auto squares = radix::linalg::lstsq<double>(col, v);
    if (s[0] != 5 || vt.cols() != 2 || u.rows() != 1 || squares.rank != 1 || squares.x[0] != 1) return 5;
    const auto [d, basis] = radix::linalg::eigh(a);
    if (d[0] <= 0 || basis.rows() != 2 || radix::linalg::eigvalsh(a)[1] != d[1]) return 6;
    if (radix::linalg::vecmat<double>(v, col)[0] != 25) return 7;
    if (radix::linalg::mean<double>(v) != 3.5) return 8;
    return radix::linalg::norm<double>(v) == 5 && radix::linalg::matvec<double>(row, v)[0] == 25 &&
                   radix::linalg::matmul(row, col)(0, 0) == 25
               ? 0
               : 1;
}
