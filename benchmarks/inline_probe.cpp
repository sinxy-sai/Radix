// Compile this translation unit separately with each SDK to check the
// generated loops without the other benchmark operations or a timer.
#include <radix/arithmetic.hpp>

using radix::VectorView;

extern "C" void abs32(VectorView<float> x, std::span<float> out) {
    for (std::size_t i = 0; i < x.size(); ++i) out[i] = radix::arithmetic::abs(x[i]);
}

extern "C" void abs64(VectorView<double> x, std::span<double> out) {
    for (std::size_t i = 0; i < x.size(); ++i) out[i] = radix::arithmetic::abs(x[i]);
}

extern "C" void sub64(VectorView<double> x, VectorView<double> y, std::span<double> out) {
    for (std::size_t i = 0; i < x.size(); ++i) out[i] = radix::arithmetic::subtract(x[i], y[i]);
}
