#include <radix/tensor.hpp>
#include <radix/gpu.hpp>

int main() {
    radix::Array<double> input({2,3});
    input.span()[1] = 7.;
    auto out = radix::reduce(input.view(), radix::Reduction::sum, radix::Axes{1});
    if (out.shape() != radix::Shape{2} || out.span()[0] != 7.) return 1;
    for (const auto& device : radix::gpu::devices())
        if (device.name.empty()) return 2;
    return 0;
}
