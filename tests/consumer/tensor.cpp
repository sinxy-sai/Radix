#include <radix/tensor.hpp>
#include <radix/gpu.hpp>
#include <radix/tensor/host.hpp>
#include <array>
#include <memory>

int main() {
    radix::Array<double> input({2,3});
    input.span()[1] = 7.;
    auto out = radix::reduce(input.view(), radix::Reduction::sum, radix::Axes{1});
    if (out.shape() != radix::Shape{2} || out.span()[0] != 7.) return 1;
    for (const auto& device : radix::gpu::devices())
        if (device.name.empty()) return 2;
    using namespace radix;
    tensor::TypedProgram program({DType::float64});
    program.output(program.append({tensor::Operation::add, 0, 0}, DType::float64));
    auto exe = std::make_shared<tensor::Executable>(
        std::move(program), std::vector<Shape>{input.shape()}, tensor::Limits{});
    const std::array source{tensor::HostView(input.view())};
    const tensor::HostPlan plan(std::move(exe), source);
    auto first = plan.run();
    input.data()[1] = 11.;
    auto second = plan.run();
    if (std::get<Array<double>>(first.front()).data()[1] != 14. ||
        std::get<Array<double>>(second.front()).data()[1] != 22.) return 3;
    plan.run_into(input.span());
    if (input.data()[1] != 22.) return 4;
    return 0;
}
