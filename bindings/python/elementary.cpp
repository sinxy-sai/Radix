#include <radix/elementary.hpp>
#include "arrays.hpp"
#include <vector>

namespace {
template<radix::Real T>
auto square_roots(const binding::Array<T>& x) {
    using Batch = radix::Buffer<T> (*)(radix::VectorView<T>);
    const auto fn = static_cast<Batch>(&radix::elementary::sqrt<T>);
    auto result = binding::compute(fn, binding::values(x));
    std::vector<py::ssize_t> shape;
    for (py::ssize_t i = 0; i < x.ndim(); ++i) shape.push_back(x.shape(i));
    return binding::output<T>(std::move(result), shape);
}
}  // namespace

void bind_elementary(py::module_ m) {
    m.def("sqrt", [](double x) { return radix::elementary::sqrt(x); });
    m.def("sqrt_array", &square_roots<float>, py::arg("x").noconvert());
    m.def("sqrt_array", &square_roots<double>, py::arg("x").noconvert());
}
