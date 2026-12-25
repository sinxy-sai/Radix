#include <radix/core.hpp>

int main() {
    radix::Array<float> col({3, 1}), row({4}), out({3, 4});
    radix::transform_into(out.view(), [](float x, float y) { return x + y + 1; }, col.view(), row.view());
    if (out.view().at({2, 3}) != 1) return 1;
    const auto fused = ((col + row) * 2.f + 3.f).eval();
    if (fused.view().at({2, 3}) != 3) return 2;
    radix::Matrix<double> m(2, 3);
    m(1, 2) = 9;
    const float values[]{1, 2, 8, 3, 4};
    const radix::MatrixView<float> strided(values, 2, 2, 3);
    return m.view()(1, 2) == 9 && strided(1, 0) == 3 && radix::backend::name()[0] ? 0 : 1;
}
