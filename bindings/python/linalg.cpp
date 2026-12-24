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

// check_ verifies that the input is a native-endian ndarray of the right
// dtype and layout, without invoking NumPy's conversion machinery. Keep
// natural alignment as a separate requirement, even for contiguous views.
template<radix::Real T>
bool ready(py::handle x) {
    if (!Array<T>::check_(x)) return false;
    const auto a = py::reinterpret_borrow<Array<T>>(x);
    return !a.size() || radix::memory::is_aligned(a.data(), alignof(T));
}

template<class Fn, class... Inputs>
auto dispatch(Fn fn, py::handle normalize, Inputs... inputs) {
    if ((ready<double>(inputs) && ...))
        return fn(py::reinterpret_borrow<Array<double>>(inputs)...);
    if ((ready<float>(inputs) && ...))
        return fn(py::reinterpret_borrow<Array<float>>(inputs)...);

    // Lists, mixed precision, byte swaps and strided/unaligned views all
    // follow the same promotion rules as the other Python modules.
    if (normalize.is_none()) throw py::type_error("expected contiguous real arrays of matching dtype");
    const auto arrays = normalize(inputs...).template cast<py::tuple>();
    if (arrays.size() != sizeof...(inputs)) throw py::type_error("invalid normalized inputs");
    return [&]<std::size_t... I>(std::index_sequence<I...>) {
        if ((ready<double>(arrays[I]) && ...))
            return fn(py::reinterpret_borrow<Array<double>>(arrays[I])...);
        if ((ready<float>(arrays[I]) && ...))
            return fn(py::reinterpret_borrow<Array<float>>(arrays[I])...);
        throw py::type_error("expected normalized real arrays");
    }(std::index_sequence_for<Inputs...>{});
}
}  // namespace

void bind_linalg(py::module_ m) {
    m.def("gemm_backend", &radix::linalg::gemm_backend);
    m.def("thread_limit", &radix::linalg::thread_limit);
    const auto normalize = py::arg("normalize") = py::none();
    m.def("sum", [](py::handle x, py::handle convert) {
        return dispatch([]<class T>(const Array<T>& a) -> double {
            return compute(radix::linalg::sum<T>, vector_view(a));
        }, convert, x);
    }, py::arg("x"), normalize);
    m.def("norm", [](py::handle x, py::handle convert) {
        return dispatch([]<class T>(const Array<T>& a) -> double {
            return compute(radix::linalg::norm<T>, vector_view(a));
        }, convert, x);
    }, py::arg("x"), normalize);
    m.def("dot", [](py::handle a, py::handle b, py::handle convert) {
        return dispatch([]<class T>(const Array<T>& x, const Array<T>& y) -> double {
            return compute(radix::linalg::dot<T>, vector_view(x), vector_view(y));
        }, convert, a, b);
    }, py::arg("a"), py::arg("b"), normalize);
    m.def("matvec", [](py::handle a, py::handle x, py::handle convert) {
        return dispatch([]<class T>(const Array<T>& matrix, const Array<T>& v) -> py::array {
            auto result = compute(radix::linalg::matvec<T>, matrix_view(matrix), vector_view(v));
            return output<T>(std::move(result), {matrix.shape(0)});
        }, convert, a, x);
    }, py::arg("a"), py::arg("x"), normalize);
    m.def("matmul", [](py::handle a, py::handle b, py::handle convert) {
        return dispatch([]<class T>(const Array<T>& x, const Array<T>& y) -> py::array {
            auto result = compute(radix::linalg::matmul<T>, matrix_view(x), matrix_view(y));
            return output<T>(std::move(result), {x.shape(0), y.shape(1)});
        }, convert, a, b);
    }, py::arg("a"), py::arg("b"), normalize);
}
