#include <radix/radix.hpp>
#include <iostream>

int main() {
    const double a[] = {1, 2, 3, 4};
    const double b[] = {5, 6};
    const auto result = radix::linalg::matmul<double>({a, 2, 2}, {b, 2, 1});
    const auto length = radix::linalg::norm<double>(b);
    std::cout << result(0, 0) << ' ' << result(1, 0) << '\n';
    return result(0, 0) == 17 && result(1, 0) == 39
        && length == radix::elementary::sqrt(61.0) ? 0 : 1;
}
