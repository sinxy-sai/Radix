#include <radix/gpu.hpp>
#include <radix/tensor.hpp>
#include "dtypes.hpp"
#include "strided.hpp"
#include <pybind11/stl.h>
#include <algorithm>
#include <memory>

namespace {

using namespace radix;

tensor::HostView host_input(py::handle a) {
    if (py::array_t<bool,0>::check_(a)) {
        // NumPy masks have byte storage. HostView reads their representation
        // with memcpy and normalizes nonzero mask bytes on entry.
        auto raw = a.attr("view")(py::dtype::of<std::uint8_t>());
        tensor::HostView view(binding::borrow<const std::uint8_t>(raw));
        view.type = DType::boolean;
        return view;
    }
    if (py::array_t<std::int32_t,0>::check_(a))
        return tensor::HostView(binding::borrow<const std::int32_t>(a));
    return binding::visit_type(a,[&]<class T>() { return tensor::HostView(binding::borrow<const T>(a)); });
}

template<class Program>
py::tuple host_results(const Program& exe, const std::vector<py::array>& args, const tensor::TypedProgram& p) {
    std::vector<tensor::HostView> inputs;
    for (const auto& a : args) inputs.push_back(host_input(a));
    auto ctx = execution::current_context();
    ctx.device = -1;
    std::vector<tensor::HostArray> results;
    {
        py::gil_scoped_release release;
        results = tensor::execute(exe,inputs,ctx);
    }
    py::tuple values(results.size());
    for (std::size_t i=0; i<results.size(); ++i) {
        // Give NumPy the original aligned allocation. A slice may keep this
        // capsule alive after both the graph and the parent array are gone.
        std::visit([&](auto& a) {
            using ArrayType=std::remove_cvref_t<decltype(a)>;
            auto dt=binding::dtype(p.types()[p.outputs()[i]]);
            const std::vector<py::ssize_t> dims(a.shape().begin(),a.shape().end());
            if (!a.size()) {
                values[i]=py::array(dt,dims);
                return;
            }
            auto storage=std::make_unique<ArrayType>(std::move(a));
            auto* data=storage->data();
            py::capsule owner(storage.get(),[](void* ptr){delete static_cast<ArrayType*>(ptr);});
            storage.release();
            values[i]=py::array(dt,dims,static_cast<void*>(data),owner);
        },results[i]);
    }
    return values;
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
    py::class_<gpu::View>(m,"DeviceView")
        .def(py::init<DeviceArray>())
        .def(py::init([](DeviceArray a, Shape shape, Strides steps, std::size_t offset, bool writable) {
            return gpu::View(std::move(a),{std::move(shape),std::move(steps)},offset,writable);
        }))
        .def_property_readonly("shape", [](const gpu::View& v){ return py::tuple(py::cast(v.shape())); })
        .def_property_readonly("steps", [](const gpu::View& v){ return py::tuple(py::cast(v.layout().strides)); })
        .def_property_readonly("origin", &gpu::View::origin)
        .def_property_readonly("writable", &gpu::View::writable)
        .def("identical", &gpu::View::identical)
        .def("overlaps", &gpu::View::overlaps);
    m.def("gpu_copy", [](const gpu::View& src, const gpu::View& dst) {
        gpu::copy_into(src,dst);
    }, py::call_guard<py::gil_scoped_release>());
    m.def("gpu_convert", [](const gpu::View& a, const py::dtype& dt) {
        const auto target=binding::code(dt);
        py::gil_scoped_release release;
        return gpu::convert(a,target);
    });
    m.def("gpu_capability", [](int device, const std::string& name, const py::dtype& dt) {
        const auto c=gpu::capability(device,name,binding::code(dt));
        return py::make_tuple(c.supported,c.reason,c.result,c.implementation,c.review);
    });
    m.def("gpu_route", [](int device, const std::string& name, const py::dtype& dt, bool flat) {
        auto limits = gpu::limits(device);
        return py::make_tuple(gpu::route(device,name,binding::code(dt),flat),limits.buffers,limits.instructions);
    });
    m.def("gpu_statistics", [](int device) {
        auto s=gpu::statistics(device);
        return py::make_tuple(s.launches,s.static_launches,s.compilations,s.synchronizations,s.copies,
                              s.read_bytes,s.written_bytes,s.host_reviews,s.replayed,s.cuda_static);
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
    m.def("gpu_eval", [](const tensor::TypedProgram& p, const std::vector<gpu::View>& data,
                        const std::vector<gpu::View>& dest) {
        gpu::evaluate_into(p,data,dest);
    }, py::call_guard<py::gil_scoped_release>());
    m.def("gpu_cast", [](const gpu::View& a, const py::dtype& t) {
        auto target = binding::code(t);
        py::gil_scoped_release release;
        return gpu::cast(a,target);
    });

}

}  // namespace

void bind_tensor(py::module_ m) {
    using namespace radix;
    using TypedSteps = std::vector<py::tuple>;
    py::class_<tensor::TypedProgram>(m,"TypedProgram")
        .def(py::init([](const std::vector<py::dtype>& types, const TypedSteps& steps,
                        const std::vector<std::size_t>& outputs) {
            std::vector<DType> inputs;
            for (const auto& t : types) inputs.push_back(binding::code(t));
            tensor::TypedProgram p(std::move(inputs));
            for (const auto& step:steps) {
                if (step.size()!=5 && step.size()!=7) throw ShapeError("invalid typed step");
                const auto name=step[0].cast<std::string>();
                auto op=tensor::collective_op(name);
                if (!tensor::collective(op)) op=name=="cast" ? tensor::Operation::cast : tensor::operation(name);
                const auto type=binding::code(step[1].cast<py::dtype>());
                tensor::AxisList axes;
                if (step.size()==7) axes=step[5].cast<tensor::AxisList>();
                p.append({op,step[2].cast<std::size_t>(),step[3].cast<std::size_t>(),step[4].cast<std::size_t>()},
                         type,std::move(axes),step.size()==7 && step[6].cast<bool>());
            }
            for (auto reg : outputs) p.output(reg);
            return p;
        }))
        .def_property_readonly("types", [](const tensor::TypedProgram& p) {
            py::list result;
            for (auto type : p.types()) result.append(binding::dtype(type));
            return py::tuple(result);
        })
        .def_property_readonly("operations", [](const tensor::TypedProgram& p) {
            py::list result;
            for (const auto& entry : p.code()) {
                const auto op=entry.instruction.op;
                result.append(tensor::collective(op) ? tensor::collective_name(op) :
                              tensor::conversion(op) ? "cast" : tensor::info(op).name);
            }
            return py::tuple(result);
        })
        .def_property_readonly("outputs", &tensor::TypedProgram::outputs);
    bind_gpu(m);
    m.def("collective_type", [](const std::string& name, const std::vector<py::dtype>& types, bool cx) {
        const auto op=tensor::collective_op(name);
        if (!tensor::collective(op) || types.size()!=tensor::arity(op))
            throw py::type_error("incorrect collective or operand count");
        std::vector<DType> args;
        if (cx) args.push_back(DType::complex64);
        for (const auto& t:types) args.push_back(binding::code(t));
        const auto compute=(op==tensor::Operation::all || op==tensor::Operation::any) ? args.back() : promote(args);
        if (auto issue=tensor::collective_issue(op,compute); !issue.empty())
            throw py::type_error(issue.data());
        return py::make_tuple(binding::dtype(compute),binding::dtype(tensor::collective_result(op,compute)));
    });
    m.def("collective_shape", [](const std::string& name, const Shape& left, const Shape& right,
                                  const tensor::AxisList& axes, bool keep) {
        return py::tuple(py::cast(tensor::collective_shape(tensor::collective_op(name),left,right,axes,keep)));
    });
    m.def("compact_shape", [](const Shape& shape, const Strides& strides) {
        return tensor::compact_shape({shape,strides});
    });
    py::class_<gpu::BoundPlan,std::shared_ptr<gpu::BoundPlan>>(m,"BoundPlan")
        .def("run", [](const gpu::BoundPlan& bound, const std::vector<gpu::View>& src) {
            const auto& binding=bound.description();
            const auto n=binding.host.size();
            py::list result;
            std::vector<std::span<std::byte>> buffers(n);
            for (std::size_t i=0; i<n; ++i) {
                if (binding.host[i]) {
                    const auto& shape=bound.output_shape(i);
                    py::array a(binding::dtype(bound.output_type(i)),
                                std::vector<py::ssize_t>(shape.begin(),shape.end()));
                    buffers[i]={static_cast<std::byte*>(a.mutable_data()),std::size_t(a.nbytes())};
                    result.append(a);
                } else result.append(py::none());
            }
            std::vector<std::optional<gpu::View>> storage;
            {
                py::gil_scoped_release release;
                storage=bound.run_mixed(src,buffers);
            }
            for (std::size_t i=0; i<n; ++i)
                if (storage[i]) result[i]=py::cast(storage[i]->storage());
            return result;
        });
    py::class_<tensor::Executable,std::shared_ptr<tensor::Executable>>(m,"Executable")
        .def(py::init([](const tensor::TypedProgram& p, std::vector<Shape> shapes, int device) {
            if (device>=0) return gpu::compile(device,p,std::move(shapes));
            return tensor::Executable(p,std::move(shapes),{.split_precision=false});
        }))
        .def_property_readonly("shapes", [](const tensor::Executable& exe){ return exe.schedule().shapes; })
        .def_property_readonly("mappings", [](const tensor::Executable& exe){ return exe.schedule().mappings; })
        .def("describe", [](const std::shared_ptr<tensor::Executable>& exe,
                            std::vector<std::optional<gpu::View>> inputs,
                            std::vector<std::optional<gpu::View>> outputs,
                            const std::vector<Strides>& strides, const std::vector<bool>& to_host) {
            const auto& schedule=exe->schedule();
            const auto device=exe->device();
            auto limits=device<0 ? tensor::Limits{.split_precision=false} : gpu::limits(device);
            if (strides.size()!=exe->program().inputs()) throw ShapeError("invalid layout count");
            std::vector<Layout> layouts;
            std::vector<Shape> uploads;
            for (std::size_t i=0; i<strides.size(); ++i) {
                layouts.push_back({schedule.shapes[i],strides[i]});
                uploads.push_back(tensor::compact_shape(layouts.back()));
            }
            std::shared_ptr<gpu::BoundPlan> bound;
            if (device>=0) {
                --limits.buffers;
                bound=std::make_shared<gpu::BoundPlan>(exe,std::move(inputs),std::move(outputs),uploads,to_host);
            }
            gpu::Binding cpu;
            if (!bound) cpu.storage=tensor::bind_storage(schedule,layouts);
            const auto& binding=bound ? bound->description() : cpu;
            py::list blocks;
            for (std::size_t i=0; i<schedule.blocks.size(); ++i) {
                const auto& b=schedule.blocks[i];
                const auto w=device<0 ? gpu::WorkPlan{} : binding.blocks[i].work;
                blocks.append(py::make_tuple(b.begin,b.end,b.inputs,b.outputs,device<0 ? "cpu" : w.route,
                                             w.temporary_bytes,w.read_bytes,w.groups,w.staged,w.rows));
            }
            return py::make_tuple(limits.buffers,limits.instructions,blocks,bound ? binding.last_use : schedule.last_use,
                                  bound ? binding.peak_intermediates : schedule.peak_intermediates,binding.temporary_bytes,binding.read_bytes,
                                  binding.staged,bound,schedule.order,binding.storage.storage,
                                  binding.upload_bytes,binding.writeback_bytes,binding.download_bytes,binding.host);
        })
        .def("run_cpu", [](const tensor::Executable& exe, const std::vector<py::array>& args) {
            if (exe.device()>=0) throw ShapeError("expected a CPU plan");
            return host_results(exe,args,exe.program());
        });
    m.def("resolve", [](const std::string& name, const std::vector<py::dtype>& types, bool complex_api) {
        std::vector<DType> args;
        for (const auto& t : types) args.push_back(binding::code(t));
        try {
            const auto op = tensor::operation(name);
            if (op==tensor::Operation::none) throw py::value_error("unknown operation");
            const auto s = tensor::resolve(op,args,complex_api);
            py::tuple operands(args.size());
            for (std::size_t i=0; i<args.size(); ++i) operands[i]=binding::dtype(s.operands[i]);
            return py::make_tuple(binding::dtype(s.compute),binding::dtype(s.result),operands);
        } catch (const std::invalid_argument& e) {
            throw py::type_error(e.what());
        }
    });
    m.def("frontends", [] {
        py::dict result;
        constexpr const char* names[]{"internal","arithmetic_real","arithmetic","elementary"};
        for (const auto& op : tensor::operations)
            result[py::str(op.name)]=py::make_tuple(names[static_cast<int>(op.frontend)],op.complex_api,
                                                  op.cpu!=tensor::CpuGroup::scalar);
        return result;
    });
    m.def("operation_info", [] {
        py::dict result;
        constexpr const char* domains[]{"real","complex","both"};
        constexpr const char* rules[]{"value","predicate","logical","select","component","exponent","scale"};
        for (const auto& op : tensor::operations)
            result[py::str(op.name)] = py::make_tuple(op.arity, domains[static_cast<int>(op.domain)],
                                                       rules[static_cast<int>(op.rule)]);
        return result;
    });
}
