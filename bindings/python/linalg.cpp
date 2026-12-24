#include <radix/linalg.hpp>
#include "arrays.hpp"

namespace {
using namespace binding;

template<radix::Real T>
radix::VectorView<T> vector_view(const Array<T>& x) {
    if (x.ndim() != 1) throw radix::ShapeError("expected a vector (rank 1)");
    return values(x);
}

template<radix::Real T>
radix::MatrixView<T> matrix_view(const Array<T>& a) {
    if (a.ndim() != 2) throw radix::ShapeError("expected a matrix (rank 2)");
    return {values(a), static_cast<std::size_t>(a.shape(0)), static_cast<std::size_t>(a.shape(1))};
}

template<radix::Real T>
void register_type(py::module_& m) {
    using A = Array<T>;
    m.def("sum", [](const A& x) {
        return compute(radix::linalg::sum<T>, vector_view(x));
    }, py::arg("x").noconvert());
    m.def("norm", [](const A& x) {
        return compute(radix::linalg::norm<T>, vector_view(x));
    }, py::arg("x").noconvert());
    m.def("dot", [](const A& a, const A& b) {
        return compute(radix::linalg::dot<T>, vector_view(a), vector_view(b));
    }, py::arg("a").noconvert(), py::arg("b").noconvert());
    m.def("matvec", [](const A& a, const A& x) {
        const auto matrix = matrix_view(a);
        auto result = compute(radix::linalg::matvec<T>, matrix, vector_view(x));
        return output<T>(std::move(result), {a.shape(0)});
    }, py::arg("a").noconvert(), py::arg("x").noconvert());
    m.def("matmul", [](const A& a, const A& b) {
        auto result = compute(radix::linalg::matmul<T>, matrix_view(a), matrix_view(b));
        return output<T>(std::move(result), {a.shape(0), b.shape(1)});
    }, py::arg("a").noconvert(), py::arg("b").noconvert());
}
}  // namespace

void bind_linalg(py::module_ m) {
    m.def("gemm_backend", &radix::linalg::gemm_backend);
    m.def("thread_limit", &radix::linalg::thread_limit);
    register_type<float>(m);
    register_type<double>(m);
}
