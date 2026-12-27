#include <radix/gpu.hpp>
#include <radix/tensor.hpp>
#include "dtypes.hpp"
#include <pybind11/complex.h>

#include <pybind11/stl.h>
#include <algorithm>
#include <memory>

namespace py = pybind11;

void bind_gpu(py::module_ m);

void bind_host_plan(py::module_ m);

void bind_tensor(py::module_ m) {
    using namespace radix;
    using TypedSteps = std::vector<py::tuple>;
    py::class_<tensor::TypedProgram>(m, "TypedProgram")
        .def(py::init([](const std::vector<py::dtype>& types, const TypedSteps& steps,
                         const std::vector<std::size_t>& outputs) {
            std::vector<DType> inputs;
            for (const auto& t : types) inputs.push_back(binding::code(t));
            tensor::TypedProgram p(std::move(inputs));
            for (const auto& step : steps) {
                if (step.size() != 5 && step.size() != 7) throw ShapeError("invalid typed step");
                const auto name = step[0].cast<std::string>();
                auto op = tensor::collective_op(name);
                if (!tensor::collective(op))
                    op = name == "cast" ? tensor::Operation::cast : tensor::operation(name);
                const auto type = binding::code(step[1].cast<py::dtype>());
                tensor::AxisList axes;
                if (step.size() == 7) axes = step[5].cast<tensor::AxisList>();
                p.append({op, step[2].cast<std::size_t>(), step[3].cast<std::size_t>(),
                          step[4].cast<std::size_t>()},
                         type, std::move(axes), step.size() == 7 && step[6].cast<bool>());
            }
            for (auto reg : outputs) p.output(reg);
            return p;
        }))
        .def_property_readonly("types",
                               [](const tensor::TypedProgram& p) {
                                   py::list result;
                                   for (auto type : p.types()) result.append(binding::dtype(type));
                                   return py::tuple(result);
                               })
        .def_property_readonly("operations",
                               [](const tensor::TypedProgram& p) {
                                   py::list result;
                                   for (const auto& entry : p.code()) {
                                       const auto op = entry.instruction.op;
                                       result.append(tensor::collective(op)   ? tensor::collective_name(op)
                                                     : tensor::conversion(op) ? "cast"
                                                                              : tensor::info(op).name);
                                   }
                                   return py::tuple(result);
                               })
        .def_property_readonly("outputs", &tensor::TypedProgram::outputs);
    bind_gpu(m);
    m.def("collective_type", [](const std::string& name, const std::vector<py::dtype>& types, bool cx) {
        const auto op = tensor::collective_op(name);
        if (!tensor::collective(op) || types.size() != tensor::arity(op))
            throw py::type_error("incorrect collective or operand count");
        std::vector<DType> args;
        if (cx) args.push_back(DType::complex64);
        for (const auto& t : types) args.push_back(binding::code(t));
        const auto compute =
            (op == tensor::Operation::all || op == tensor::Operation::any) ? args.back() : promote(args);
        if (auto issue = tensor::collective_issue(op, compute); !issue.empty())
            throw py::type_error(issue.data());
        return py::make_tuple(binding::dtype(compute),
                              binding::dtype(tensor::collective_result(op, compute)));
    });
    m.def("collective_shape", [](const std::string& name, const Shape& left, const Shape& right,
                                 const tensor::AxisList& axes, bool keep) {
        return py::tuple(
            py::cast(tensor::collective_shape(tensor::collective_op(name), left, right, axes, keep)));
    });
    m.def("compact_shape",
          [](const Shape& shape, const Strides& strides) { return tensor::compact_shape({shape, strides}); });
    py::class_<tensor::Executable, std::shared_ptr<tensor::Executable>>(m, "Executable")
        .def(py::init([](const tensor::TypedProgram& p, std::vector<Shape> shapes, int device) {
            if (device >= 0) return gpu::compile(device, p, std::move(shapes));
            return tensor::Executable(p, std::move(shapes), {.split_precision = false});
        }))
        .def_property_readonly("shapes", [](const tensor::Executable& exe) { return exe.schedule().shapes; })
        .def_property_readonly("mappings",
                               [](const tensor::Executable& exe) { return exe.schedule().mappings; })
        .def("describe", [](const std::shared_ptr<tensor::Executable>& exe,
                            std::vector<std::optional<gpu::View>> inputs,
                            std::vector<std::optional<gpu::View>> outputs,
                            const std::vector<Strides>& strides, const std::vector<bool>& to_host) {
            const auto& schedule = exe->schedule();
            const auto device = exe->device();
            auto limits = device < 0 ? tensor::Limits{.split_precision = false} : gpu::limits(device);
            if (strides.size() != exe->program().inputs()) throw ShapeError("invalid layout count");
            std::vector<Layout> layouts;
            std::vector<Shape> uploads;
            for (std::size_t i = 0; i < strides.size(); ++i) {
                layouts.push_back({schedule.shapes[i], strides[i]});
                uploads.push_back(tensor::compact_shape(layouts.back()));
            }
            std::shared_ptr<gpu::BoundPlan> bound;
            if (device >= 0) {
                --limits.buffers;
                bound = std::make_shared<gpu::BoundPlan>(exe, std::move(inputs), std::move(outputs), uploads,
                                                         to_host);
            }
            gpu::Binding cpu;
            if (!bound) cpu.storage = tensor::bind_storage(schedule, layouts);
            const auto& binding = bound ? bound->description() : cpu;
            py::list blocks;
            for (std::size_t i = 0; i < schedule.blocks.size(); ++i) {
                const auto& b = schedule.blocks[i];
                const auto w = device < 0 ? gpu::WorkPlan{} : binding.blocks[i].work;
                blocks.append(py::make_tuple(b.begin, b.end, b.inputs, b.outputs,
                                             device < 0 ? "cpu" : w.route, w.temporary_bytes, w.read_bytes,
                                             w.groups, w.staged, w.rows));
            }
            return py::make_tuple(
                limits.buffers, limits.instructions, blocks, bound ? binding.last_use : schedule.last_use,
                bound ? binding.peak_intermediates : schedule.peak_intermediates, binding.temporary_bytes,
                binding.read_bytes, binding.staged, bound, schedule.order, binding.storage.storage,
                binding.upload_bytes, binding.writeback_bytes, binding.download_bytes, binding.host);
        });
    bind_host_plan(m);
    m.def("resolve", [](const std::string& name, const std::vector<py::dtype>& types, bool complex_api) {
        std::vector<DType> args;
        for (const auto& t : types) args.push_back(binding::code(t));
        try {
            const auto op = tensor::operation(name);
            if (op == tensor::Operation::none) throw py::value_error("unknown operation");
            const auto s = tensor::resolve(op, args, complex_api);
            py::tuple operands(args.size());
            for (std::size_t i = 0; i < args.size(); ++i) operands[i] = binding::dtype(s.operands[i]);
            return py::make_tuple(binding::dtype(s.compute), binding::dtype(s.result), operands);
        } catch (const std::invalid_argument& e) {
            throw py::type_error(e.what());
        }
    });
    m.def("frontends", [] {
        py::dict result;
        constexpr const char* names[]{"internal", "arithmetic_real", "arithmetic", "elementary"};
        for (const auto& op : tensor::operations)
            result[py::str(op.name)] = py::make_tuple(names[static_cast<int>(op.frontend)], op.complex_api,
                                                      op.cpu != tensor::CpuGroup::scalar);
        return result;
    });
    m.def("operation_info", [] {
        py::dict result;
        constexpr const char* domains[]{"real", "complex", "both"};
        constexpr const char* rules[]{"value",     "predicate", "logical", "select",
                                      "component", "exponent",  "scale"};
        for (const auto& op : tensor::operations)
            result[py::str(op.name)] = py::make_tuple(op.arity, domains[static_cast<int>(op.domain)],
                                                      rules[static_cast<int>(op.rule)]);
        return result;
    });
}
