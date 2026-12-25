#include <radix/core/precision.hpp>
#include <radix/core/error.hpp>
#include <functional>

namespace radix {
namespace {
template<Real From, Real To>
void cast(VectorView<From> input, std::span<To> output) {
    if (input.size() != output.size()) throw ShapeError("conversion size mismatch");
    if (input.empty()) return;
    const std::less<const void*> before;
    if (before(input.data(), output.data() + output.size()) && before(output.data(), input.data() + input.size()))
        throw ShapeError("overlapping conversion");
    for (std::size_t i = 0; i < input.size(); ++i) output[i] = static_cast<To>(input[i]);
}
}  // namespace

void convert(VectorView<float> input, std::span<double> output) { cast(input, output); }
void convert(VectorView<double> input, std::span<float> output) { cast(input, output); }

}  // namespace radix
