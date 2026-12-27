#include "launch.hpp"
#include <radix/core/memory.hpp>
#include <algorithm>
#include <limits>

namespace radix::gpu {

namespace {
using tensor::Operation;
using Slot = std::optional<View>;

std::size_t add_bytes(std::size_t a, std::size_t b) {
    if (a > std::numeric_limits<std::size_t>::max() - b) throw ShapeError("workspace size overflow");
    return a + b;
}
} // namespace

static Binding bind_impl(const tensor::Executable& exe, std::span<const Slot> inputs,
                         std::span<const Slot> outputs, const std::vector<Shape>& uploads,
                         const std::vector<bool>& to_host) {
    const auto device = exe.device();
    const auto& p = exe.program();
    const auto& s = exe.schedule();
    if (device < 0 || inputs.size() != p.inputs() || outputs.size() != p.outputs().size())
        throw ShapeError("invalid GPU plan bindings");
    std::vector<const View*> physical(p.types().size());
    auto validate = [&](std::size_t id, const View& v) {
        if (v.device() != device || v.dtype() != p.types()[id] || v.shape() != s.shapes[id])
            throw ShapeError("GPU binding does not match plan");
    };
    auto bytes = [&](std::size_t id) {
        return memory::checked_product(element_count(s.shapes[id]), width(p.types()[id]));
    };
    for (std::size_t i = 0; i < inputs.size(); ++i)
        if (inputs[i]) {
            validate(i, *inputs[i]);
            physical[i] = &*inputs[i];
        }
    Binding result;
    if ((!uploads.empty() && uploads.size() != inputs.size()) ||
        (!to_host.empty() && to_host.size() != outputs.size()))
        throw ShapeError("incorrect binding metadata");
    std::vector<Layout> layouts;
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        if (inputs[i])
            layouts.push_back(inputs[i]->layout());
        else {
            const auto& shape = uploads.empty() ? s.shapes[i] : uploads[i];
            layouts.push_back(tensor::stored_as(s.shapes[i], shape));
            result.upload_bytes = add_bytes(
                result.upload_bytes, memory::checked_product(element_count(shape), width(p.types()[i])));
        }
    }
    result.storage = tensor::bind_storage(s, layouts);
    result.last_use = s.last_use;
    result.host_index.resize(p.types().size(), outputs.size());
    result.host.resize(outputs.size());
    result.final.resize(p.types().size(), outputs.size());
    std::size_t live = 0;
    const bool stage_alias =
        s.blocks.size() != 1 || tensor::collective(s.blocks.front().kind) ||
        std::any_of(p.outputs().begin(), p.outputs().end(), [&](auto reg) { return reg < p.inputs(); });
    for (std::size_t i = 0; i < outputs.size(); ++i) {
        const auto id = p.outputs()[i];
        if (!to_host.empty() && to_host[i]) {
            if (outputs[i]) throw ShapeError("conflicting output locations");
            if (id >= p.inputs()) {
                const auto op = p.code()[id - p.inputs()].instruction.op;
                result.host[i] = op == Operation::sum || op == Operation::mean || op == Operation::dot ||
                                 op == Operation::vdot;
            }
            if (!result.host[i]) result.download_bytes = add_bytes(result.download_bytes, bytes(id));
        }
        if (result.host[i]) {
            result.host_index[id] = i;
            continue;
        }
        result.final[id] = i;
        if (id >= p.inputs()) physical[id] = nullptr; // last destination owns this register
        if (!outputs[i]) continue;
        const auto& v = *outputs[i];
        validate(id, v);
        if (!v.writable()) throw ShapeError("read-only GPU destination");
        for (const auto& other : outputs.first(i))
            if (other && v.overlaps(*other)) throw ShapeError("overlapping GPU outputs");
        if (std::any_of(inputs.begin(), inputs.end(), [&](const Slot& src) {
                return src && v.overlaps(*src) && (stage_alias || !v.identical(*src));
            })) {
            result.staged.push_back(i);
            live = add_bytes(live, bytes(id));
        } else if (id >= p.inputs())
            physical[id] = &v;
    }
    result.temporary_bytes = live;
    // A value finalized on the host only needs device storage until
    // its last device consumer, even when it is also an exported root.
    for (const auto& b : s.blocks)
        for (auto id : b.inputs)
            if (result.host_index[id] < outputs.size() && result.final[id] == outputs.size())
                result.last_use[id] = b.end - 1;
    std::size_t live_count = 0;
    auto layout = [&](std::size_t reg) -> const Layout& {
        return physical[reg] ? physical[reg]->layout() : result.storage.layouts[reg];
    };
    auto flat = [&](std::size_t id) {
        return (!physical[id] || !physical[id]->origin()) &&
               is_contiguous(layout(id).shape, layout(id).strides);
    };
    for (const auto& b : s.blocks) {
        const auto id = b.outputs.front();
        const auto& shape = result.storage.storage[id];
        const auto& step = p.code()[s.order[b.begin]];
        const auto& ins = step.instruction;
        const auto& a = s.shapes[ins.left];
        const auto t = step.compute;
        const bool full = flat(id) && (!physical[id] || physical[id]->storage().bytes() == bytes(id));
        auto& bound = result.blocks.emplace_back();
        auto& work = bound.work;
        work.shape = shape;
        if (tensor::collective(b.kind) && b.kind < Operation::dot)
            bound.reduction.emplace(layout(ins.left), step.axes, step.keepdims);
        if (b.kind == Operation::sum || b.kind == Operation::mean) {
            work = sum_work(device, t, *bound.reduction, !full, b.kind == Operation::mean);
        } else if (b.kind == Operation::dot || b.kind == Operation::vdot) {
            work = dot_work(device, t, element_count(a), flat(ins.left) && flat(ins.right));
            if (!full) work.temporary_bytes = std::max(work.temporary_bytes, bytes(id));
        } else if (tensor::matrix_product(b.kind)) {
            const auto m = b.kind == Operation::vecmat ? 1 : a.front();
            const auto n = b.kind == Operation::matvec ? 1 : shape.back();
            work = matrix_work(device, t, m, a.back(), n, false);
            work.shape = shape;
        } else if (tensor::collective(b.kind)) {
            work.route = route(device, tensor::collective_name(b.kind), t, false);
            work.staged = !full;
            if (work.staged) work.temporary_bytes = bytes(id);
        } else {
            for (auto reg : b.inputs) {
                const auto strides = b.map_input(bound.inputs.size(), layout(reg).strides);
                bound.inputs.push_back({shape, strides});
            }
            const auto& kernel = *b.kernel;
            const bool direct = kernel.code().size() == 1 && flat(id) &&
                                std::all_of(b.inputs.begin(), b.inputs.end(),
                                            [&](auto i) { return flat(i) && s.shapes[i] == shape; });
            work.route = route(device,
                               direct && !tensor::conversion(ins.op) ? tensor::info(ins.op).name
                                                                     : std::string_view("program"),
                               t, direct);
            if (b.conversion && physical[id] && !flat(id)) work.temporary_bytes = bytes(id);
        }
        if ((b.kind == Operation::sum || b.kind == Operation::mean || b.kind == Operation::dot ||
             b.kind == Operation::vdot) &&
            (result.final[id] != outputs.size() || result.last_use[id] < p.code().size()))
            result.writeback_bytes = add_bytes(result.writeback_bytes, bytes(id));
        for (auto i : b.outputs)
            if (result.last_use[i] != p.code().size()) {
                ++live_count;
                live = add_bytes(live, memory::checked_product(element_count(result.storage.storage[i]),
                                                               width(p.types()[i])));
            }
        result.peak_intermediates = std::max(result.peak_intermediates, live_count);
        result.temporary_bytes = std::max(result.temporary_bytes, add_bytes(live, work.temporary_bytes));
        result.read_bytes = add_bytes(result.read_bytes, work.read_bytes);
        for (auto i : b.inputs)
            if (i >= p.inputs() && result.last_use[i] < b.end) {
                --live_count;
                live -=
                    memory::checked_product(element_count(result.storage.storage[i]), width(p.types()[i]));
            }
    }
    return result;
}

Binding bind(const tensor::Executable& exe, std::span<const Slot> inputs, std::span<const Slot> outputs) {
    return bind_impl(exe, inputs, outputs, {}, {});
}

BoundPlan::BoundPlan(std::shared_ptr<const tensor::Executable> exe, std::vector<Slot> inputs,
                     std::vector<Slot> outputs, std::vector<Shape> uploads, std::vector<bool> to_host)
    : exe_(std::move(exe)), inputs_(std::move(inputs)), outputs_(std::move(outputs)) {
    if (!exe_) throw ShapeError("missing executable");
    binding_ = bind_impl(*exe_, inputs_, outputs_, uploads, to_host);
    // Default-construct each noncopyable cache entry in its final slot.
    // This also avoids a fill constructor for arrays of once_flags.
    launches_ = std::make_shared_for_overwrite<detail::PreparedLaunch[]>(binding_.blocks.size());
}

} // namespace radix::gpu
