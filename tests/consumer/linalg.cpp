#include <radix/linalg.hpp>

int main() {
    const double v[]{3, 4};
    const radix::MatrixView<double> row(v, 1, 2), col(v, 2, 1);
    return radix::linalg::norm<double>(v) == 5 &&
           radix::linalg::matvec<double>(row, v)[0] == 25 &&
           radix::linalg::matmul(row, col)(0, 0) == 25 ? 0 : 1;
}
