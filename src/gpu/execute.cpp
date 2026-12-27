#include "launch.hpp"
#include <radix/core/memory.hpp>
#include <algorithm>
#include <array>

namespace radix::gpu {

namespace {
// Static CUDA kernels take flat, unbroadcast real operands in argument order.
// Aliases are safe because every lane reads its inputs before writing.
bool try_fixed(Driver& d, const tensor::TypedProgram& p, const View& dst, std::span<void* const> args,
               std::size_t count) {
    const auto ins = p.code().front().instruction;
    const auto name = std::string(tensor::info(ins.op).name) + (wide_type(dst.dtype()) ? "_f64" : "_f32");
    std::lock_guard lock(d.mutex);
    void* ordered[]{args[ins.left], args[ins.right], args.back(), args.back()};
    const auto arity = tensor::info(ins.op).arity;
    if (arity == 3) ordered[2] = args[ins.third];
    return d.fixed(name, std::span{ordered}.first(arity + 1), count, count);
}
using tensor::Operation;
using Slot = std::optional<View>;

View row(const View& a) {
    return View(a.storage(), {{1, a.shape()[0]}, {0, a.layout().strides[0]}}, a.origin(), a.writable());
}

View column(const View& a) {
    return View(a.storage(), {{a.shape()[0], 1}, {a.layout().strides[0], 0}}, a.origin(), a.writable());
}

// Finalized host bytes may also feed a later block or a resident result.
void publish(std::span<const std::byte> bytes, const View& dst) {
    if (!dst.origin() && dst.storage().bytes() == bytes.size() &&
        is_contiguous(dst.shape(), dst.layout().strides)) {
        auto storage = dst.storage();
        storage.upload(bytes);
    } else {
        Array temp(dst.device(), dst.dtype(), dst.shape());
        temp.upload(bytes);
        copy_into(View(temp), dst);
    }
}

void run_collective(const BoundBlock& block, const tensor::TypedInstruction& step,
                    std::span<const View* const> values, const View& dst, detail::PreparedLaunch* prepared) {
    const auto& work = block.work;
    const auto& ins = step.instruction;
    const auto& a = *values[ins.left];
    if (ins.op <= Operation::norm) {
        const auto reduction = static_cast<Reduction>(int(ins.op) - int(Operation::sum));
        run_reduction(work, *block.reduction, a, reduction, dst, prepared);
    } else if (ins.op <= Operation::any) {
        if (work.staged) {
            const View tmp(Array(a.device(), DType::boolean, dst.shape()));
            run_mask(*block.reduction, a, ins.op == Operation::all, tmp, prepared);
            copy_into(tmp, dst);
        } else
            run_mask(*block.reduction, a, ins.op == Operation::all, dst, prepared);
    } else if (ins.op <= Operation::vdot) {
        std::array<std::byte, 16> scalar;
        auto bytes = std::span{scalar}.first(width(a.dtype()));
        run_dot(work, a, *values[ins.right], bytes, ins.op == Operation::vdot, prepared);
        publish(bytes, dst);
    } else if (ins.op == Operation::matvec)
        run_matrix(work, a, column(*values[ins.right]), column(dst), prepared);
    else if (ins.op == Operation::vecmat)
        run_matrix(work, row(a), *values[ins.right], row(dst), prepared);
    else
        run_matrix(work, a, *values[ins.right], dst, prepared);
}
} // namespace

static void run_bound(const tensor::Executable& exe, const Binding& binding, std::span<const View> inputs,
                      std::span<const Slot> outputs, std::span<const std::span<std::byte>> host = {},
                      detail::PreparedLaunch* launches = nullptr, std::span<const Slot> resident = {}) {
    const auto& p = exe.program();
    const auto& s = exe.schedule();
    const auto& final = binding.final;
    auto& d = driver(exe.device());
    // Borrow bound views, including their shape and stride vectors. Only
    // temporaries and alias buffers need independent ownership. Size those
    // vectors once so pointers stay valid until the last consumer returns.
    std::vector<const View*> values(p.types().size());
    for (std::size_t i = 0; i < p.inputs(); ++i) values[i] = inputs.empty() ? &*resident[i] : &inputs[i];
    std::vector<Slot> staged(binding.staged.empty() ? 0 : outputs.size());
    for (auto i : binding.staged)
        staged[i].emplace(Array(exe.device(), outputs[i]->dtype(), outputs[i]->shape()));
    auto destination = [&](std::size_t i) -> const View& {
        return staged.empty() || !staged[i] ? *outputs[i] : *staged[i];
    };
    std::vector<Slot> temporaries(binding.peak_intermediates ? p.code().size() : 0);
    auto release = [&](const tensor::Block& b) {
        for (auto id : b.inputs) {
            if (id >= p.inputs() && binding.last_use[id] < b.end) {
                temporaries[id - p.inputs()].reset();
                values[id] = nullptr;
            }
        }
    };
    for (std::size_t j = 0; j < s.blocks.size(); ++j) {
        const auto& b = s.blocks[j];
        const auto& bound = binding.blocks[j];
        auto* prepared = launches ? launches + j : nullptr;
        const auto& work = bound.work;
        const auto reg = b.outputs.front();
        const auto target = binding.host_index[reg];
        const auto& step = p.code()[s.order[b.begin]];
        if (target < outputs.size()) {
            const auto& ins = step.instruction;
            const auto& a = *values[ins.left];
            if (b.kind == Operation::sum || b.kind == Operation::mean)
                run_sum(work, *bound.reduction, a, host[target], b.kind == Operation::mean, prepared);
            else
                run_dot(work, a, *values[ins.right], host[target], b.kind == Operation::vdot, prepared);
            if (final[reg] < outputs.size())
                values[reg] = &destination(final[reg]);
            else if (binding.last_use[reg] < s.order.size())
                values[reg] =
                    &temporaries[reg - p.inputs()].emplace(Array(exe.device(), p.types()[reg], work.shape));
            if (values[reg]) publish(host[target], *values[reg]);
            release(b);
            continue;
        }
        for (auto id : b.outputs) {
            if (final[id] < outputs.size())
                values[id] = &destination(final[id]);
            else
                values[id] = &temporaries[id - p.inputs()].emplace(
                    Array(exe.device(), p.types()[id], binding.storage.storage[id]),
                    binding.storage.layouts[id], 0, tensor::collective(b.kind));
        }
        const auto n = element_count(work.shape);
        if (tensor::collective(b.kind)) {
            run_collective(bound, step, values, *values[reg], prepared);
        } else if (n) {
            // Only data pointers vary between calls. Materialize layout
            // objects inside the one-time generator whenever possible.
            std::array<void*, max_kernel_buffers> pointers;
            const auto count = b.inputs.size() + b.outputs.size();
            if (count >= pointers.size()) throw ShapeError("too many GPU kernel arguments");
            auto args = std::span{pointers}.first(count);
            auto it = args.begin();
            for (auto id : b.inputs) *it++ = Access::get(values[id]->storage());
            for (auto id : b.outputs) *it++ = Access::get(values[id]->storage());
            const auto input_view = [&](std::size_t i) {
                const auto& value = *values[b.inputs[i]];
                return View(value.storage(), bound.inputs[i], value.origin(), false);
            };
            const auto output_view = [&](std::size_t id) {
                return final[id] < outputs.size() ? *values[id] : View(values[id]->storage());
            };
            if (b.conversion) {
                const auto& out = *values[reg];
                if (final[reg] >= outputs.size() ||
                    (!out.origin() && is_contiguous(out.shape(), out.layout().strides)))
                    dispatch(d, prepared, args, n,
                             [&] { return source::cast(d.api_kind, input_view(0), out.dtype()); });
                else
                    copy_into(View(convert(input_view(0), out.dtype())), out);
            } else if (work.route != "cuda_static" || !try_fixed(d, *b.kernel, *values[reg], args, n)) {
                dispatch(d, prepared, args, n, [&] {
                    std::vector<View> src, dst;
                    src.reserve(b.inputs.size());
                    dst.reserve(b.outputs.size());
                    for (std::size_t i = 0; i < b.inputs.size(); ++i) src.push_back(input_view(i));
                    for (auto id : b.outputs) dst.push_back(output_view(id));
                    return source::program(d.api_kind, *b.kernel, src, dst);
                });
            }
        }
        release(b);
    }
    for (std::size_t i = 0; i < outputs.size(); ++i) {
        const auto id = p.outputs()[i];
        if (binding.host[i]) {
            const auto from = binding.host_index[id];
            if (i != from) std::copy(host[from].begin(), host[from].end(), host[i].begin());
        } else if (id < p.inputs() || i != final[id])
            copy_into(*values[id], destination(i));
    }
    for (auto i : binding.staged) copy_into(destination(i), *outputs[i]);
}

std::vector<View> BoundPlan::run(std::span<const View> inputs) const {
    auto slots = run_mixed(inputs, {});
    std::vector<View> result;
    result.reserve(slots.size());
    for (auto& slot : slots) result.push_back(std::move(*slot));
    return result;
}

std::vector<Slot> BoundPlan::run_mixed(std::span<const View> inputs,
                                       std::span<const std::span<std::byte>> host) const {
    const auto& p = exe_->program();
    const auto& shapes = exe_->schedule().shapes;
    if (inputs.empty()) {
        if (std::any_of(inputs_.begin(), inputs_.end(), [](const Slot& v) { return !v; }))
            throw ShapeError("missing fresh input for GPU plan");
    } else if (inputs.size() != inputs_.size())
        throw ShapeError("incorrect bound input count");
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        const auto& v = inputs[i];
        if (inputs_[i]) {
            if (!v.identical(*inputs_[i])) throw ShapeError("changed resident view requires rebinding");
        } else {
            if (v.device() != exe_->device() || v.dtype() != p.types()[i] || v.shape() != shapes[i] ||
                v.origin() || tensor::compact_shape(v.layout()) != binding_.storage.storage[i] ||
                !is_contiguous(binding_.storage.storage[i], v.layout().strides))
                throw ShapeError("changed upload layout requires rebinding");
            for (const auto& dst : outputs_)
                if (dst && v.overlaps(*dst)) throw ShapeError("fresh input overlaps a bound destination");
        }
    }
    auto targets = outputs_;
    for (std::size_t i = 0; i < targets.size(); ++i) {
        const auto id = p.outputs()[i];
        if (binding_.host[i]) {
            if (host.size() != targets.size() ||
                host[i].size() != memory::checked_product(element_count(shapes[id]), width(p.types()[id])))
                throw ShapeError("incorrect host result buffer");
            for (std::size_t j = 0; j < i; ++j)
                if (binding_.host[j] && memory::overlaps(host[j], host[i]))
                    throw ShapeError("overlapping host outputs");
        } else if (!targets[i])
            targets[i].emplace(Array(exe_->device(), p.types()[id], shapes[id]));
    }
    run_bound(*exe_, binding_, inputs, targets, host, launches_.get(), inputs_);
    return targets;
}

void evaluate_into(const tensor::Executable& exe, std::span<const View> inputs,
                   std::span<const View> outputs) {
    const std::vector<Slot> src(inputs.begin(), inputs.end()), dst(outputs.begin(), outputs.end());
    run_bound(exe, gpu::bind(exe, src, dst), inputs, dst);
}

void evaluate_into(const tensor::TypedProgram& p, std::span<const View> inputs,
                   std::span<const View> outputs) {
    if (inputs.empty()) throw ShapeError("missing GPU inputs");
    std::vector<Shape> shapes;
    for (const auto& v : inputs) shapes.push_back(v.shape());
    evaluate_into(compile(inputs.front().device(), p, std::move(shapes)), inputs, outputs);
}

Array evaluate(const tensor::Program& p, std::span<const Array> inputs) {
    if (inputs.size() != p.inputs()) throw ShapeError("incorrect GPU input count");
    const auto type = inputs.front().dtype();
    auto program = p.typed(type);
    Shape shape;
    std::vector<View> views;
    for (const auto& a : inputs) {
        shape = broadcast_shape(shape, a.shape());
        views.emplace_back(a);
    }
    Array result(inputs.front().device(), type, shape);
    const View dst(result);
    evaluate_into(program, views, {&dst, 1});
    return result;
}

} // namespace radix::gpu
