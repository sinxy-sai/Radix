#include <radix/core.hpp>
#include "arrays.hpp"
#include "dtypes.hpp"
#include <pybind11/stl.h>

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

template<radix::Real T>
py::array empty_array(std::size_t count) {
    const auto size = static_cast<py::ssize_t>(count);
    return binding::array_result(radix::memory::detail::BufferAccess::output<T>(count), 1, &size);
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
    m.def("cpu_info", [] {
        const auto& hw = backend::cpu_info();
        return py::make_tuple(hw.logical_threads, hw.l1_data_bytes, hw.l2_bytes, hw.l3_bytes,
                              hw.avx2, hw.fma, hw.avx512, hw.vnni,
                              hw.physical_cores, hw.numa_nodes, hw.shared_l3_groups, hw.neon, hw.sve);
    });
    m.def("thread_limit", &execution::thread_limit);
    m.def("clear_cache", &memory::clear_cache);
    m.def("cached_bytes", &memory::cached_bytes);
    m.def("on_gpu", [] { return execution::current_context().device >= 0; });
    m.def("context", [] {
        auto ctx = execution::current_context();
        return py::make_tuple(ctx.threads, ctx.grain, static_cast<int>(ctx.simd), ctx.device);
    });
    m.def("set_context", [](std::size_t threads, std::size_t grain, int simd, int device) {
        if (simd < 0 || simd > 2 || device < -1) throw py::value_error("invalid execution context");
        execution::set_context({threads, grain, static_cast<execution::Simd>(simd), device});
    });
    m.def("broadcast_shape", [](const std::vector<Shape>& shapes) {
        Shape result;
        for (const auto& shape : shapes) result = broadcast_shape(result, shape);
        return result;
    });
    m.def("result_type", [](const std::vector<py::dtype>& types) {
        std::vector<DType> codes;
        for (const auto& t : types) codes.push_back(binding::code(t));
        return binding::dtype(promote(codes));
    });
    m.def("precision", [](py::dtype dt) {
        const auto type = binding::code(dt);
        const auto p = precision(type);
        return py::make_tuple(binding::dtype(computation_type(type, type)), binding::dtype(p.accumulator),
                              p.digits, p.needs_product_residual);
    });
    m.def("can_cast", [](py::dtype src, py::dtype dst) {
        return can_cast(binding::code(src), binding::code(dst));
    });
    m.def("convert", [](py::handle src, py::handle dst) {
        auto run = [&]<class X, class Y>() {
            auto a = py::reinterpret_borrow<binding::Array<X>>(src);
            auto b = py::reinterpret_borrow<binding::Array<Y>>(dst);
            if (!b.writeable()) throw py::value_error("read-only conversion output");
            auto in = binding::values(a);
            std::span<Y> out(b.mutable_data(), static_cast<std::size_t>(b.size()));
            py::gil_scoped_release release;
            convert(in, out);
        };
        if (binding::ready<float>(src) && binding::ready<double>(dst)) run.template operator()<float,double>();
        else if (binding::ready<double>(src) && binding::ready<float>(dst)) run.template operator()<double,float>();
        else throw py::type_error("conversion needs contiguous FP32 and FP64 arrays");
    });
    m.def("schedule", [](std::size_t n, std::size_t tasks, std::size_t bytes, unsigned work) {
        if (work > 2 || !bytes) throw py::value_error("invalid scheduling request");
        const auto plan = execution::current_context().schedule(n, tasks, bytes, static_cast<execution::Work>(work));
        return py::make_tuple(plan.workers, plan.grain, plan.tile);
    });
    m.def("empty_f32", &empty_array<float>);
    m.def("empty_f64", &empty_array<double>);
    m.def("empty", [](std::size_t count, const py::dtype& dtype) {
        if (dtype.equal(py::dtype::of<float>())) return empty_array<float>(count);
        if (dtype.equal(py::dtype::of<double>())) return empty_array<double>(count);
        if (dtype.equal(py::dtype::of<Complex<float>>())) return zeros<Complex<float>>(count);
        if (dtype.equal(py::dtype::of<Complex<double>>())) return zeros<Complex<double>>(count);
        throw py::type_error("empty requires a floating or complex dtype");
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
