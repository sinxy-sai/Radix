#include <radix/core/matrix.hpp>
#include "check.hpp"

int main() {
    const float a[] = {1, 2, -99, 3, 4};
    const radix::MatrixView<float> v(a, 2, 2, 3);
    check(v.row_stride() == 3 && v(1, 0) == 3, "padded matrix view");
    radix::Matrix<double> storage(2, 3);
    storage(1, 2) = 42;
    check(storage.view()(1, 2) == 42 && storage.data()[5] == 42, "row-major ownership");
    check(radix::MatrixView<double>({}, 2, 0, 0).cols() == 0, "zero width");
    expect_error<std::invalid_argument>([&] { radix::MatrixView<float> m(a, 2, 2); }, "size mismatch");
    expect_error<std::invalid_argument>([&] { radix::MatrixView<float> m(a, 2, 2, 1); }, "short stride");
    expect_error<std::invalid_argument>([&] { radix::MatrixView<float> m(a, 2, 2, 4); }, "short buffer");
    constexpr auto max = std::numeric_limits<std::size_t>::max();
    expect_error<std::length_error>([&] { radix::Matrix<double> m(max, 2); }, "shape overflow");
    expect_error<std::invalid_argument>([&] { radix::MatrixView<float> m(a, max, 1, max); }, "stride overflow");
}
