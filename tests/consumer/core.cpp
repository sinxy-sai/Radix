#include <radix/core.hpp>

int main() {
    radix::Matrix<double> m(2, 3);
    m(1, 2) = 9;
    const float values[]{1, 2, 8, 3, 4};
    const radix::MatrixView<float> strided(values, 2, 2, 3);
    return m.view()(1, 2) == 9 && strided(1, 0) == 3 && radix::backend::name()[0] ? 0 : 1;
}
