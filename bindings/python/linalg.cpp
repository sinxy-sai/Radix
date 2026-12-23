#include <radix/linalg.hpp>
#include "arrays.hpp"

namespace {
template<radix::Real T>
void register_type(py::module_& m) {
    using namespace binding;
    using A = Array<T>;
    m.def("sum", [](const A& x) {
        return compute(radix::linalg::sum<T>, values(x, 1));
    }, py::arg("x").noconvert());
    m.def("norm", [](const A& x) {
        return compute(radix::linalg::norm<T>, values(x, 1));
    }, py::arg("x").noconvert());
    m.def("dot", [](const A& a, const A& b) {
        return compute(radix::linalg::dot<T>, values(a, 1), values(b, 1));
    }, py::arg("a").noconvert(), py::arg("b").noconvert());
    m.def("matmul", [](const A& a, const A& b) {
        return output(compute(radix::linalg::matmul<T>, matrix(a), matrix(b)));
    }, py::arg("a").noconvert(), py::arg("b").noconvert());
}
}  // namespace

void bind_linalg(py::module_ m) {
    register_type<float>(m);
    register_type<double>(m);
}
