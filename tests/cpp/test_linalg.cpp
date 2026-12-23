#include <radix/linalg.hpp>
#include "check.hpp"
#include <cmath>

template<radix::Real T>
void run() {
    namespace la = radix::linalg;
    const T big = std::ldexp(T{1}, std::numeric_limits<T>::digits + 1);
    const T x[] = {big, 1, -big};
    const T ones[] = {1, 1, 1};
    const T pair[] = {3, 4};
    check(la::sum<T>(x) == 1, "cancellation in sum");
    check(la::dot<T>(x, ones) == 1, "cancellation in dot");
    const T eps = std::numeric_limits<T>::epsilon();
    const T left[] = {1 + eps, -1}, right[] = {1 - eps, 1};
    check(la::dot<T>(left, right) == -(eps * eps), "product roundoff");
    check(la::matmul<T>({x, 1, 3}, {ones, 3, 1})(0, 0) == 1, "cancellation in matmul");
    check(la::norm<T>(pair) == 5 && la::norm<T>({}) == 0, "norm");
    const T a[] = {1, 2, -99, 3, 4};
    const T b[] = {5, -99, 6};
    const auto product = la::matmul<T>({a, 2, 2, 3}, {b, 2, 1, 2});
    check(product(0, 0) == 17 && product(1, 0) == 39, "padded matmul");
    check(la::matmul<T>({{}, 2, 0}, {{}, 0, 3})(1, 2) == 0, "empty reduction");
    expect_error<std::invalid_argument>([&] { (void)la::dot<T>(pair, x); }, "dot length");
    expect_error<std::invalid_argument>([&] { (void)la::matmul<T>({x, 3, 1}, {b, 3, 1}); }, "matrix shape");
}

int main() {
    run<float>();
    run<double>();
}
