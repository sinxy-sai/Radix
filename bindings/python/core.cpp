#include <radix/core.hpp>
#include "arrays.hpp"

namespace {

template<radix::Real T>
py::tuple float_info() {
    using Traits = radix::NumericTraits<T>;
    return py::make_tuple(py::dtype::of<T>(), Traits::bits, Traits::digits,
                          Traits::epsilon, Traits::min_normal, Traits::min_subnormal,
                          Traits::max_finite, py::dtype::of<typename Traits::accumulator_type>());
}

template<radix::Real T>
py::tuple math_constants() {
    using namespace radix::constants;
    return py::make_tuple(pi<T>, tau<T>, e<T>, ln2<T>, sqrt2<T>);
}

template<radix::Scalar T>
py::array zeros(std::size_t count) {
    auto result = count <= 65536 / sizeof(T) ? radix::Buffer<T>(count)
        : binding::compute([](std::size_t n) { return radix::Buffer<T>(n); }, count);
    const auto size = static_cast<py::ssize_t>(count);
    return binding::array_result(std::move(result), 1, &size);
}

}  // namespace

void bind_core(py::module_ m) {
    using namespace radix;
    py::register_local_exception<ShapeError>(m, "ShapeError", PyExc_ValueError);
    py::register_local_exception<SizeOverflowError>(m, "SizeOverflowError", PyExc_OverflowError);
    m.attr("alignment") = memory::alignment;
    m.attr("backend") = radix::backend::name();
    m.attr("fma_enabled") = radix::backend::fma_enabled();
    m.attr("cpu_profile") = radix::backend::cpu_profile();
    m.def("kernel_for", [](std::string_view name, unsigned bits, std::size_t n, bool broadcast) {
        const auto op = backend::operation(name);
        if (op == backend::Op::none) throw py::value_error("unknown elementwise operation");
        return backend::kernel_name(backend::select(op, bits, n, broadcast));
    });
    m.def("finfo", [](const py::dtype& dtype) {
        if (dtype.equal(py::dtype::of<float>())) return float_info<float>();
        if (dtype.equal(py::dtype::of<double>())) return float_info<double>();
        throw py::type_error("finfo requires float32 or float64");
    });
    m.def("constants", [](const py::dtype& dtype) {
        if (dtype.equal(py::dtype::of<float>())) return math_constants<float>();
        if (dtype.equal(py::dtype::of<double>())) return math_constants<double>();
        throw py::type_error("constants requires float32 or float64");
    });
    m.def("zeros_f32", &zeros<float>);
    m.def("zeros_f64", &zeros<double>);
    m.def("zeros", [](std::size_t count, const py::dtype& dtype) {
        if (dtype.equal(py::dtype::of<float>())) return zeros<float>(count);
        if (dtype.equal(py::dtype::of<double>())) return zeros<double>(count);
        if (dtype.equal(py::dtype::of<Complex<float>>())) return zeros<Complex<float>>(count);
        if (dtype.equal(py::dtype::of<Complex<double>>())) return zeros<Complex<double>>(count);
        throw py::type_error("zeros requires float32, float64, complex64 or complex128");
    });
}
