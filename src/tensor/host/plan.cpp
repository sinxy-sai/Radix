#include "plan.hpp"
#include <cstring>

namespace radix::tensor {
namespace host {

void check_inputs(const Executable& exe, std::span<const HostView> inputs) {
    const auto& p = exe.program();
    const auto& s = exe.schedule();
    if (inputs.size() != p.inputs()) throw ShapeError("incorrect input count");
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        const auto& v = inputs[i];
        if (v.type != p.types()[i] || v.layout.shape != s.shapes[i] ||
            v.layout.strides.size() != v.layout.shape.size())
            throw ShapeError("host binding does not match plan");
        const auto [lo, hi] = offset_range(v.layout.shape, v.layout.strides);
        if (hi < 0) continue;
        if (!v.data) throw ShapeError("missing host input data");
        const auto width = storage_type(v.type, []<Storage T> { return sizeof(T); });
        (void)memory::checked_product(static_cast<std::size_t>(hi - lo + 1), width);
    }
}

StoragePlan storage(const ExecutionPlan& s, std::span<const HostView> inputs) {
    std::vector<Layout> layouts;
    layouts.reserve(inputs.size());
    for (const auto& input : inputs) layouts.push_back(input.layout);
    return bind_storage(s, layouts);
}

} // namespace host

struct HostPlan::State {
    std::shared_ptr<const Executable> exe;
    std::vector<HostView> inputs;
    host::Prepared prepared;

    State(std::shared_ptr<const Executable> program, std::span<const HostView> views)
        : exe(std::move(program)), inputs(views.begin(), views.end()) {
        if (!exe || exe->device() >= 0) throw ShapeError("expected a CPU plan");
        host::check_inputs(*exe, inputs);
        const auto& s = exe->schedule();
        const bool single = host::direct(*exe);
        if (!single) prepared.storage = host::storage(s, inputs);
        prepared.tiles.resize(s.blocks.size());
        for (std::size_t i = 0; i < s.blocks.size(); ++i) {
            const auto& b = s.blocks[i];
            if (collective(b.kind)) continue;
            const auto& shape = (single ? s.shapes : prepared.storage.storage)[b.outputs.front()];
            if (single) {
                prepared.direct_inputs.reserve(b.inputs.size());
                for (auto id : b.inputs) prepared.direct_inputs.push_back(inputs[id]);
            }
            auto it = host::iteration(b, shape, [&](std::size_t k) -> const Strides& {
                const auto id = b.inputs[k];
                return (single ? inputs[id].layout : prepared.storage.layouts[id]).strides;
            });
            auto code = host::compile_tile(b, it, inputs, b.inputs);
            prepared.tiles[i].emplace(host::TilePlan{std::move(it), std::move(code)});
        }
    }
};

HostPlan::HostPlan(std::shared_ptr<const Executable> exe, std::span<const HostView> inputs)
    : state_(std::make_shared<State>(std::move(exe), inputs)) {
}

std::span<const HostView> HostPlan::inputs() const& noexcept {
    return state_->inputs;
}

std::vector<HostArray> HostPlan::run(execution::Context ctx) const {
    return host::run(*state_->exe, state_->inputs, ctx, &state_->prepared);
}

void HostPlan::assign(DType type, std::span<std::byte> output, execution::Context ctx) const {
    const auto& exe = *state_->exe;
    const auto& p = exe.program();
    if (p.outputs().size() != 1) throw ShapeError("expected a single result");
    const auto id = p.outputs().front();
    if (p.types()[id] != type) throw ShapeError("output dtype does not match plan");
    const auto& s = exe.schedule();
    const auto width = host::storage_type(type, []<Storage T> { return sizeof(T); });
    if (memory::checked_product(element_count(s.shapes[id]), width) != output.size())
        throw ShapeError("output size does not match plan");
    const auto& prepared = state_->prepared;
    if (!output.empty() && host::direct(exe) && prepared.tiles.front() &&
        host::write_contiguous(s.blocks.front(), prepared.direct_inputs, *prepared.tiles.front(), type,
                               output, ctx))
        return;
    // Collectives, arbitrary strides and overlapping ranges are safe with
    // the ordinary staged execution, including errors in earlier blocks.
    auto values = run(ctx);
    if (!output.empty())
        std::visit([&](const auto& value) { std::memcpy(output.data(), value.data(), output.size()); },
                   values.front());
}

} // namespace radix::tensor
