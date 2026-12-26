#include <radix/gpu.hpp>
#include <radix/tensor.hpp>
#include "dtypes.hpp"
#include "strided.hpp"
#include <pybind11/stl.h>

namespace {

using namespace radix;

using Steps = std::vector<std::tuple<std::string, std::size_t, std::size_t, std::size_t>>;

tensor::Program program(std::size_t inputs, const Steps& steps) {
    const auto& names = tensor::operation_names;
    std::vector<tensor::Instruction> code;
    for (const auto& [name, i, j, k] : steps) {
        const auto p = std::find(std::begin(names), std::end(names), name);
        if (p == std::end(names)) throw py::value_error("unknown expression operation");
        code.push_back({static_cast<tensor::Operation>(p - names.begin()), i, j, k});
    }
    return tensor::Program(inputs, std::move(code));
}

template<class T, class Compute>
py::object output(const Shape& shape, const Compute& compute) {
    const auto n = element_count(shape);
    auto data = [&] {
        if constexpr (Real<T>) return memory::detail::BufferAccess::output<T>(n);
        else return Buffer<T>(n);
    }();
    {
        py::gil_scoped_release release;
        compute(ArrayView<T>(data.span(), shape));
    }
    const std::vector<py::ssize_t> dims(shape.begin(), shape.end());
    return binding::array_result(std::move(data), static_cast<int>(dims.size()), dims.data());
}

void bind_gpu(py::module_ m) {
    using DeviceArray = gpu::Array;
    py::class_<DeviceArray>(m, "DeviceArray")
        .def_property_readonly("device", &DeviceArray::device)
        .def_property_readonly("shape", [](const DeviceArray& a) { return py::tuple(py::cast(a.shape())); })
        .def_property_readonly("dtype", [](const DeviceArray& a) { return binding::dtype(a.dtype()); })
        .def_property_readonly("nbytes", &DeviceArray::bytes)
        .def("reshape", &DeviceArray::reshape)
        .def("numpy", [](const DeviceArray& a) {
            auto shape = a.shape();
            py::array out(binding::dtype(a.dtype()), std::vector<py::ssize_t>(shape.begin(), shape.end()));
            auto data = static_cast<std::byte*>(out.mutable_data());
            {
                py::gil_scoped_release release;
                a.download({data, a.bytes()});
            }
            return out;
        });
    m.def("gpu_empty", [](int device, const py::dtype& dt, Shape shape) {
        return DeviceArray(device,binding::code(dt),std::move(shape));
    });
    m.def("gpu_copy", [](const DeviceArray& src, const Shape& shape, const Strides& from,
                         std::size_t start, DeviceArray& dst, const Strides& to, std::size_t origin) {
        gpu::copy_into(src,{shape,from},start,dst,{shape,to},origin);
    }, py::call_guard<py::gil_scoped_release>());
    m.def("gpu_reduce", [](const DeviceArray& a, int op, const std::optional<Axes>& axes, bool keep) {
        return gpu::reduce(a,static_cast<Reduction>(op),axes,keep);
    }, py::call_guard<py::gil_scoped_release>());
    m.def("gpu_convert", [](const DeviceArray& a, const py::dtype& dt) {
        const auto target=binding::code(dt);
        py::gil_scoped_release release;
        return gpu::convert(a,target);
    });
    m.def("gpu_supports", [](int device, const std::string& name, const py::dtype& dt) {
        const auto& names=tensor::operation_names;
        auto it=std::find(names.begin(),names.end(),name);
        return it!=names.end() && gpu::supports(device,static_cast<tensor::Operation>(it-names.begin()),binding::code(dt));
    });
    m.def("backend_status", [] {
        py::list out;
        for (const auto& s: gpu::backend_status())
            out.append(py::make_tuple(s.backend,s.built,s.available,s.reason));
        return out;
    });
    m.def("devices", [] {
        py::list result;
        for (auto& d : gpu::devices()) result.append(py::make_tuple(d.name,d.vendor,d.bytes,d.compute_units,
                                                                     d.fp64,d.accurate_divide,d.backend));
        return result;
    });
    m.def("upload", [](int device, py::array x) {
        if (!binding::ready<float>(x) && !binding::ready<double>(x) &&
            !binding::Array<bool>::check_(x) && !binding::Array<std::int32_t>::check_(x) &&
            !binding::Array<Complex<float>>::check_(x) && !binding::Array<Complex<double>>::check_(x))
            throw py::type_error("GPU upload requires contiguous supported storage");
        Shape shape;
        for (py::ssize_t i=0; i<x.ndim(); ++i) shape.push_back(x.shape(i));
        const auto bytes = std::span(static_cast<const std::byte*>(x.data()), static_cast<std::size_t>(x.nbytes()));
        const auto type = binding::code(x.dtype());
        py::gil_scoped_release release;
        DeviceArray result(device, type, std::move(shape));
        result.upload(bytes);
        return result;
    });
    m.def("synchronize", &gpu::synchronize, py::call_guard<py::gil_scoped_release>());
    m.def("gpu_pool_info", [](int device) {
        auto info = gpu::pool_info(device);
        return py::make_tuple(info.cached_bytes, info.limit_bytes, info.hits, info.misses);
    });
    m.def("gpu_clear_cache", &gpu::clear_cache, py::call_guard<py::gil_scoped_release>());
    m.def("gpu_set_cache_limit", &gpu::set_cache_limit, py::call_guard<py::gil_scoped_release>());
    m.def("gpu_eval", [](const std::vector<DeviceArray>& data, const Steps& steps) {
        auto p = program(data.size(), steps);
        py::gil_scoped_release release;
        return gpu::evaluate(p, data);
    });
    m.def("gpu_component", &gpu::component, py::call_guard<py::gil_scoped_release>());
    m.def("gpu_cast", [](const DeviceArray& a, const py::dtype& t) {
        auto target = binding::code(t);
        py::gil_scoped_release release;
        return gpu::cast(a,target);
    });
    m.def("gpu_dot", [](const DeviceArray& a, const DeviceArray& b) {
        py::array out(binding::dtype(a.dtype()), std::vector<py::ssize_t>{});
        auto data = std::span{static_cast<std::byte*>(out.mutable_data()), static_cast<std::size_t>(out.nbytes())};
        py::gil_scoped_release release;
        gpu::dot(a,b,data);
        return out;
    });
    m.def("gpu_matmul", &gpu::matmul, py::call_guard<py::gil_scoped_release>());
    m.def("gpu_sum", [](const DeviceArray& a, const std::optional<Axes>& axes, bool keepdims) {
        if (a.dtype()<DType::float32) throw py::type_error("sum requires floating inputs");
        ReductionPlan plan({a.shape(), contiguous_strides(a.shape())}, axes, keepdims);
        auto fn = [&](auto dst) { gpu::sum(a, axes, keepdims,
                                           std::as_writable_bytes(std::span{dst.data(),dst.size()})); };
        if (a.dtype() == DType::complex64) return output<Complex<float>>(plan.shape(), fn);
        if (a.dtype() == DType::complex128) return output<Complex<double>>(plan.shape(), fn);
        return a.dtype() == DType::float32 ? output<float>(plan.shape(), fn) : output<double>(plan.shape(), fn);
    });
}

}  // namespace

void bind_tensor(py::module_ m) {
    using namespace radix;
    bind_gpu(m);
    m.def("operation_info", [] {
        py::dict result;
        constexpr const char* domains[]{"real","complex","both"};
        constexpr const char* rules[]{"value","predicate","logical","select","component","exponent","scale"};
        for (const auto& op : tensor::operations)
            result[py::str(op.name)] = py::make_tuple(op.arity, domains[static_cast<int>(op.domain)],
                                                       rules[static_cast<int>(op.rule)]);
        return result;
    });
    m.def("evaluate", [](py::tuple args, const Steps& steps, py::handle out) {
        const auto p = program(args.size(), steps);
        return binding::visit_type(args[0], [&]<class T>() -> py::object {
            std::vector<ArrayView<const T>> inputs;
            Shape shape;
            for (auto a : args) {
                inputs.push_back(binding::borrow<const T>(a));
                shape = broadcast_shape(shape, inputs.back().shape());
            }
            auto compute = [&](ArrayView<T> dst) { tensor::evaluate<T>(p, inputs, dst); };
            if (out.is_none()) return output<T>(shape, compute);
            auto dst = binding::borrow<T>(out);
            {
                py::gil_scoped_release release;
                compute(dst);
            }
            return py::reinterpret_borrow<py::object>(out);
        });
    });
    m.def("reduce", [](py::handle x, int operation, const std::optional<Axes>& axes, bool keepdims) {
        return binding::visit_type(x, [&]<class T>() {
            auto input = binding::borrow<const T>(x);
            ReductionPlan plan(input.layout(), axes, keepdims);
            return output<T>(plan.shape(), [&](ArrayView<T> dst) {
                reduce_into<T>(dst, input, static_cast<Reduction>(operation), plan);
            });
        });
    });
    m.def("complex_dot", [](py::handle x, py::handle y, bool conjugate) {
        auto run = [&]<class T>() {
            using C = Complex<T>;
            if (!binding::Array<C>::check_(x) || !binding::Array<C>::check_(y))
                throw py::type_error("expected contiguous complex vectors");
            const auto a = py::reinterpret_borrow<binding::Array<C>>(x);
            const auto b = py::reinterpret_borrow<binding::Array<C>>(y);
            if (a.ndim()!=1 || b.ndim()!=1) throw ShapeError("expected two vectors");
            return py::cast(binding::compute(tensor::dot<T>, binding::values(a), binding::values(b), conjugate));
        };
        return binding::Array<Complex<float>>::check_(x) ? run.template operator()<float>()
                                                         : run.template operator()<double>();
    });
    m.def("complex_matmul", [](py::handle x, py::handle y) {
        auto run = [&]<class T>() {
            using C = Complex<T>;
            auto a = binding::borrow<const C>(x);
            auto b = binding::borrow<const C>(y);
            if (a.rank()!=2 || b.rank()!=2 || a.shape()[1]!=b.shape()[0]) throw ShapeError("matrix shape mismatch");
            return output<C>({a.shape()[0], b.shape()[1]}, [&](auto dst) { tensor::matmul<T>(a,b,dst); });
        };
        return py::array_t<Complex<float>,0>::check_(x) ? run.template operator()<float>()
                                                         : run.template operator()<double>();
    });
    m.def("complex_component", [](py::handle x, bool phase) {
        auto run = [&]<class T>() {
            auto input = binding::borrow<const Complex<T>>(x);
            return output<T>(input.shape(), [&](auto dst) {
                transform_into(dst, [&](Complex<T> a) { return phase ? std::arg(a) : std::abs(a); }, input);
            });
        };
        return py::array_t<Complex<float>,0>::check_(x) ? run.template operator()<float>()
                                                         : run.template operator()<double>();
    });
}
