#include <radix/signal.hpp>
#include "arrays.hpp"

namespace {
template<radix::Real T>
void register_type(py::module_& m) {
    using namespace binding;
    using C = radix::Complex<T>;
    m.def("correlate2d", [](const Array<T>& image, const Array<T>& kernel) {
        return output(compute(radix::signal::correlate2d<T>, matrix(image), matrix(kernel)));
    }, py::arg("image").noconvert(), py::arg("kernel").noconvert());
    m.def("fft", [](const Array<C>& x) {
        return output<C>(compute(radix::signal::fft<T>, values(x, 1)), {x.size()});
    }, py::arg("x").noconvert());
    m.def("ifft", [](const Array<C>& x) {
        return output<C>(compute(radix::signal::ifft<T>, values(x, 1)), {x.size()});
    }, py::arg("x").noconvert());
}
}  // namespace

void bind_signal(py::module_ m) {
    register_type<float>(m);
    register_type<double>(m);
}
