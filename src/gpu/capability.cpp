#include "dialect.hpp"
#include "codegen/symbols.hpp"

namespace radix::gpu {

Statistics statistics(int device) {
    auto& d = driver(device);
    std::lock_guard lock(d.mutex);
    return d.stats;
}

namespace {
using tensor::Operation;

std::string_view support_issue(const Device& device, Operation op, DType type) {
    using tensor::ResultRule;
    if (wide_type(type) && !device.fp64) return "FP64 unavailable";
    if (tensor::collective(op)) return tensor::collective_issue(op, type);
    if (op < Operation::add || op >= Operation::count) return "unknown operation";
    const auto& spec = tensor::info(op);
    if (op == Operation::divide && type == DType::float32 && !device.accurate_divide)
        return "correctly rounded FP32 division unavailable";
    if (type == DType::boolean && spec.rule == ResultRule::predicate) type = DType::float32;
    if (spec.rule == ResultRule::logical && type != DType::boolean) return "boolean mask required";
    if (spec.domain == tensor::Domain::real && complex_type(type)) return "real inputs required";
    if (spec.domain == tensor::Domain::complex && !complex_type(type)) return "complex inputs required";
    if (type > DType::complex128 ||
        (type < DType::float32 &&
         !(type == DType::boolean && (spec.rule == ResultRule::logical || spec.rule == ResultRule::select))))
        return "specify floating computation dtype after promotion";
    return {};
}
} // namespace

Capability capability(int device, tensor::Operation op, DType type) {
    const auto& d = driver(device);
    if (auto issue = support_issue(d.desc, op, type); !issue.empty()) return {false, issue, {}};
    if (tensor::matrix_product(op)) return {true, {}, "product", "device", "conditional"};
    if (op == Operation::dot || op == Operation::vdot) return {true, {}, "product", "host", "finalize"};
    if (tensor::collective(op)) {
        const bool finalize = op == Operation::sum || op == Operation::mean;
        return {true, {}, "reduction", "host", finalize ? "finalize" : "none"};
    }
    const auto call = source::real_call(op);
    const bool custom = complex_type(type) || call.library || source::dialect(d.api_kind).replacement(op);
    return {true, {}, custom ? "library" : call.name.empty() ? "operator" : "builtin"};
}

Capability capability(int device, std::string_view name, DType type) {
    const auto op = tensor::canonical_operation(name, type);
    if (op != Operation::none) return capability(device, op, type);
    if (name == "asarray" || name == "empty" || name == "copy" || name == "zeros" || name == "ones" ||
        name == "full") {
        const auto& d = driver(device).desc;
        if (wide_type(type) && !d.fp64) return {false, "FP64 unavailable", {}};
        if (!tensor::register_type(type)) return {false, "unsupported device storage", {}};
        return {true, {}, "storage"};
    }
    return capability(device, tensor::collective_op(name), type);
}

namespace {
bool fixed_op(tensor::Operation op) {
    using tensor::Operation;
    return (op >= Operation::add && op <= Operation::divide) || op == Operation::multiply_add ||
           op == Operation::fma;
}
} // namespace

std::string_view route(int device, std::string_view name, DType type, bool flat) {
    const auto& d = driver(device);
    if (d.api_kind == ApiKind::cuda) {
        const bool real = type == DType::float32 || type == DType::float64;
        const auto op = tensor::canonical_operation(name, type);
        if (flat && real && (fixed_op(op) || name == "dot" || name == "vdot") &&
            statistics(device).cuda_static)
            return "cuda_static";
        return "nvrtc";
    }
    return d.desc.backend;
}

bool supports(int device, tensor::Operation op, DType type) {
    return support_issue(driver(device).desc, op, type).empty();
}

namespace {
void check_support(int device, const tensor::TypedProgram& p, const tensor::ExecutionPlan& schedule) {
    const auto& d = driver(device);
    for (std::size_t i = 0; i < p.types().size(); ++i) {
        if (!schedule.needed[i]) continue;
        if (wide_type(p.types()[i]) && !d.desc.fp64) throw std::invalid_argument("FP64 unavailable");
        if (i < p.inputs()) continue;
        const auto& step = p.code()[i - p.inputs()];
        const auto op = step.instruction.op;
        if (tensor::conversion(op)) continue;
        if (auto issue = support_issue(d.desc, op, step.compute); !issue.empty())
            throw std::invalid_argument(std::string(issue));
    }
}
} // namespace

tensor::Limits limits(int device) {
    return {.buffers = driver(device).api_kind == ApiKind::metal ? 31u : max_kernel_buffers};
}

tensor::ExecutionPlan execution_plan(int device, const tensor::TypedProgram& p) {
    auto budget = limits(device);
    --budget.buffers;
    auto schedule = tensor::plan(p, budget);
    check_support(device, p, schedule);
    return schedule;
}

tensor::Executable compile(int device, const tensor::TypedProgram& p, std::vector<Shape> shapes) {
    auto budget = limits(device);
    --budget.buffers; // One runtime metadata buffer per dynamic kernel.
    tensor::Executable exe(p, std::move(shapes), budget, device);
    check_support(device, p, exe.schedule());
    return exe;
}

} // namespace radix::gpu
