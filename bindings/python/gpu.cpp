#include <radix/gpu.hpp>
#include "arrays.hpp"
#include "dtypes.hpp"
#include <pybind11/stl.h>

void bind_gpu(py::module_ m) {
    using namespace radix;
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
        return DeviceArray(device, binding::code(dt), std::move(shape));
    });
    py::class_<gpu::View>(m, "DeviceView")
        .def(py::init<DeviceArray>())
        .def(py::init([](DeviceArray a, Shape shape, Strides steps, std::size_t offset, bool writable) {
            return gpu::View(std::move(a), {std::move(shape), std::move(steps)}, offset, writable);
        }))
        .def_property_readonly("shape", [](const gpu::View& v) { return py::tuple(py::cast(v.shape())); })
        .def_property_readonly("steps",
                               [](const gpu::View& v) { return py::tuple(py::cast(v.layout().strides)); })
        .def_property_readonly("origin", &gpu::View::origin)
        .def_property_readonly("writable", &gpu::View::writable)
        .def("identical", &gpu::View::identical)
        .def("overlaps", &gpu::View::overlaps);
    m.def(
        "gpu_copy", [](const gpu::View& src, const gpu::View& dst) { gpu::copy_into(src, dst); },
        py::call_guard<py::gil_scoped_release>());
    m.def("gpu_convert", [](const gpu::View& a, const py::dtype& dt) {
        const auto target = binding::code(dt);
        py::gil_scoped_release release;
        return gpu::convert(a, target);
    });
    m.def("gpu_capability", [](int device, const std::string& name, const py::dtype& dt) {
        const auto c = gpu::capability(device, name, binding::code(dt));
        return py::make_tuple(c.supported, c.reason, c.result, c.implementation, c.review);
    });
    m.def("gpu_route", [](int device, const std::string& name, const py::dtype& dt, bool flat) {
        auto limits = gpu::limits(device);
        return py::make_tuple(gpu::route(device, name, binding::code(dt), flat), limits.buffers,
                              limits.instructions);
    });
    m.def("gpu_statistics", [](int device) {
        auto s = gpu::statistics(device);
        return py::make_tuple(s.launches, s.static_launches, s.compilations, s.synchronizations, s.copies,
                              s.read_bytes, s.written_bytes, s.host_reviews, s.replayed, s.parameter_bytes,
                              s.cuda_static);
    });
    m.def("backend_status", [] {
        py::list out;
        for (const auto& s : gpu::backend_status())
            out.append(py::make_tuple(s.backend, s.built, s.available, s.reason));
        return out;
    });
    m.def("devices", [] {
        py::list result;
        for (auto& d : gpu::devices())
            result.append(py::make_tuple(d.name, d.vendor, d.bytes, d.compute_units, d.fp64,
                                         d.accurate_divide, d.backend));
        return result;
    });
    m.def("upload", [](int device, py::array x) {
        if (!binding::ready<float>(x) && !binding::ready<double>(x) && !binding::Array<bool>::check_(x) &&
            !binding::Array<std::int32_t>::check_(x) && !binding::Array<Complex<float>>::check_(x) &&
            !binding::Array<Complex<double>>::check_(x))
            throw py::type_error("GPU upload requires contiguous supported storage");
        Shape shape;
        for (py::ssize_t i = 0; i < x.ndim(); ++i) shape.push_back(x.shape(i));
        const auto bytes =
            std::span(static_cast<const std::byte*>(x.data()), static_cast<std::size_t>(x.nbytes()));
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
    m.def(
        "gpu_eval",
        [](const tensor::TypedProgram& p, const std::vector<gpu::View>& data,
           const std::vector<gpu::View>& dest) { gpu::evaluate_into(p, data, dest); },
        py::call_guard<py::gil_scoped_release>());
    m.def("gpu_cast", [](const gpu::View& a, const py::dtype& t) {
        auto target = binding::code(t);
        py::gil_scoped_release release;
        return gpu::cast(a, target);
    });

    py::class_<gpu::BoundPlan, std::shared_ptr<gpu::BoundPlan>>(m, "BoundPlan")
        .def(
            "run",
            [](const gpu::BoundPlan& bound, const std::vector<gpu::View>& src) {
                const auto& binding = bound.description();
                const auto n = binding.host.size();
                py::list result;
                std::vector<std::span<std::byte>> buffers(n);
                for (std::size_t i = 0; i < n; ++i) {
                    if (binding.host[i]) {
                        const auto& shape = bound.output_shape(i);
                        py::array a(binding::dtype(bound.output_type(i)),
                                    std::vector<py::ssize_t>(shape.begin(), shape.end()));
                        buffers[i] = {static_cast<std::byte*>(a.mutable_data()), std::size_t(a.nbytes())};
                        result.append(a);
                    } else
                        result.append(py::none());
                }
                std::vector<std::optional<gpu::View>> storage;
                {
                    py::gil_scoped_release release;
                    storage = bound.run_mixed(src, buffers);
                }
                for (std::size_t i = 0; i < n; ++i)
                    if (storage[i]) result[i] = py::cast(storage[i]->storage());
                return result;
            },
            py::arg("inputs") = py::tuple());
}
