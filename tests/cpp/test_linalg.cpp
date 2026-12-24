#include <radix/linalg.hpp>
#include "check.hpp"

#include <cmath>
#include <limits>

namespace la = radix::linalg;

template<radix::Real T>
void run() {
    using L = std::numeric_limits<T>;
    const T big = L::max(), tiny = L::denorm_min(), inf = L::infinity(), nan = L::quiet_NaN();
    check(la::sum<T>({}) == 0 && la::dot<T>({}, {}) == 0 && la::norm<T>({}) == 0, "empty");
    const T v[]{3, 4}, one[]{1};
    check(la::norm<T>(v) == 5 && la::dot<T>(v, v) == 25, "vector");
    const T cancel[]{big, big, 1, -big, -big};
    check(la::sum<T>(cancel) == 1, "intermediate overflow");
    const T factors[]{big, T{0.5}, big}, weights[]{2, 2, -2};
    check(la::dot<T>(factors, weights) == 1, "overflowing products");
    const T sub[]{tiny, tiny}, halves[]{T{0.5}, T{0.5}};
    check(la::dot<T>(sub, halves) == tiny, "combine two half subnormals");
    const T unit[]{1 + L::epsilon(), -1}, other[]{1 - L::epsilon(), 1};
    check(la::dot<T>(unit, other) == -L::epsilon() * L::epsilon(), "product residual");
    const T large[]{big / 2, big / 2};
    check(la::norm<T>(sub) == tiny && std::isfinite(la::norm<T>(large)), "norm scaling");
    const T special[]{nan, -inf};
    check(la::norm<T>(special) == inf && std::isnan(la::sum<T>(special)), "nonfinite");
    expect_error<radix::ShapeError>([&] { (void)la::dot<T>(v, one); }, "dot lengths");

    const T values[]{1, 2, 99, 3, 4};
    const radix::MatrixView<T> a(values, 2, 2, 3);
    const auto y = la::matvec<T>(a, v);
    check(y[0] == 11 && y[1] == 25 && radix::memory::is_aligned(y.data()), "strided matvec");
    const auto square = la::matmul(a, a);
    check(square(0, 0) == 7 && square(1, 1) == 22, "strided matmul");
    radix::Matrix<T> rhs(2, 65);
    for (std::size_t j = 0; j < rhs.cols(); ++j) {
        rhs(0, j) = T(j);
        rhs(1, j) = T{1};
    }
    const auto product = la::matmul(a, rhs.view());
    for (std::size_t j = 0; j < rhs.cols(); ++j)
        check(product(0, j) == T(j + 2) && product(1, j) == T(3 * j + 4), "block tail");

    const radix::MatrixView<T> empty({}, 3, 0), other_empty({}, 0, 5);
    const auto zeros = la::matmul(empty, other_empty);
    check(zeros.rows() == 3 && zeros.cols() == 5 && zeros(2, 4) == 0, "empty contraction");
    check(la::matvec<T>(empty, {})[2] == 0, "empty matvec");
    expect_error<radix::ShapeError>([&] { (void)la::matvec<T>(a, one); }, "matvec lengths");
    expect_error<radix::ShapeError>([&] { (void)la::matmul(a, empty); }, "matmul shapes");
}

int main() {
    run<float>();
    run<double>();
}
