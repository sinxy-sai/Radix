#include <radix/core/execution.hpp>
#include <radix/tensor.hpp>
#include <radix/linalg.hpp>
#include "host/plan.hpp"
#include <radix/gpu.hpp>
#include <cstring>
#include <optional>

namespace radix::tensor {
namespace {
using host::allocate;
using Registers = std::vector<std::optional<HostArray>>;

HostArray packed(const HostView& v);

std::vector<HostArray> on_device(const Executable& exe, std::span<const HostView> inputs) {
    const auto device = exe.device();
    const auto& p = exe.program();
    std::vector<std::optional<gpu::View>> bindings;
    bindings.reserve(inputs.size());
    for (auto input : inputs) {
        const auto shape = compact_shape(input.layout);
        gpu::Array a(device, input.type, shape);
        auto logical = stored_as(input.layout.shape, shape);
        input.layout.shape = shape;
        if (is_contiguous(shape, input.layout.strides))
            a.upload({input.data, a.bytes()});
        else {
            auto data = packed(input);
            std::visit([&](auto& x) { a.upload(std::as_bytes(x.span())); }, data);
        }
        bindings.emplace_back(std::in_place, std::move(a), std::move(logical), 0, false);
    }
    const auto n = p.outputs().size();
    gpu::BoundPlan plan(std::make_shared<Executable>(exe), std::move(bindings),
                        std::vector<std::optional<gpu::View>>(n), {}, std::vector<bool>(n, true));
    std::vector<HostArray> results;
    results.reserve(n);
    std::vector<std::span<std::byte>> buffers;
    for (auto reg : p.outputs()) {
        results.push_back(allocate(p.types()[reg], exe.schedule().shapes[reg]));
        std::visit([&](auto& a) { buffers.push_back(std::as_writable_bytes(a.span())); }, results.back());
    }
    auto dst = plan.run_mixed({}, buffers);
    for (std::size_t i = 0; i < n; ++i)
        if (dst[i]) dst[i]->storage().download(buffers[i]);
    return results;
}

// A HostView points at logical element zero, which can be the last element
// of the backing allocation. Preserve its signed strides for reductions.
template <Scalar T> ArrayView<const T> view_of(const HostView& v) {
    const auto& [shape, strides] = v.layout;
    const auto [lo, hi] = offset_range(shape, strides);
    const auto* ptr = reinterpret_cast<const T*>(v.data);
    return {{lo ? ptr + lo : ptr, static_cast<std::size_t>(hi - lo + 1)},
            shape,
            strides,
            static_cast<std::size_t>(-lo)};
}

HostArray packed(const HostView& v) {
    auto result = allocate(v.type, v.layout.shape);
    const Layout* layout = &v.layout;
    std::visit(
        [&](auto& a) {
            using T = std::remove_cvref_t<decltype(*a.data())>;
            IterationPlan it({&layout, 1}, a.view().layout());
            for (std::size_t row = 0; row < it.blocks(); ++row) {
                for (std::size_t j = 0; j < it.width(); ++j) {
                    const auto offset = it.offset(0, row) + std::ptrdiff_t(j) * it.step(0);
                    auto& value = a.data()[it.offset(1, row) + j];
                    std::memcpy(&value, v.data + offset * std::ptrdiff_t(sizeof(T)), sizeof(T));
                    if constexpr (std::same_as<T, Mask>) value = value == Mask::no ? Mask::no : Mask::yes;
                }
            }
        },
        result);
    return result;
}

template <Scalar T>
HostArray collect(const TypedInstruction& step, const HostView& x, const HostView& y, const Shape& shape) {
    const auto op = step.instruction.op;
    if (op <= Operation::norm) {
        const auto reduction = static_cast<Reduction>(int(op) - int(Operation::sum));
        if constexpr (!Real<T>) {
            if (op == Operation::norm) {
                // Flatten the two components into the same scaled norm.
                using R = typename T::value_type;
                auto dims = x.layout.shape;
                auto axes = step.axes;
                if (axes) {
                    for (auto& i : *axes)
                        if (i < 0) i += std::ptrdiff_t(dims.size());
                    axes->push_back(std::ptrdiff_t(dims.size()));
                }
                dims.push_back(2);
                auto steps = x.layout.strides;
                for (auto& stride : steps) stride = stride_product(stride, 2);
                steps.push_back(1);
                const auto [lo, hi] = offset_range(dims, steps);
                const auto* base = reinterpret_cast<const R*>(x.data);
                ArrayView<const R> parts({lo ? base + lo : base, static_cast<std::size_t>(hi - lo + 1)}, dims,
                                         steps, static_cast<std::size_t>(-lo));
                ReductionPlan plan(parts.layout(), axes, step.keepdims);
                auto result = memory::detail::ArrayAccess::output<R>(shape);
                reduce_into<R>(ArrayView<R>(result.span(), plan.shape()), parts, reduction, plan);
                return result;
            }
        }
        return radix::reduce(view_of<T>(x), reduction, step.axes, step.keepdims);
    }
    auto a = view_of<T>(x), b = view_of<T>(y);
    if (op == Operation::matvec) return linalg::matvec<T>(a, b);
    if (op == Operation::vecmat) return linalg::vecmat<T>(a, b);
    if (op == Operation::matmul) return linalg::matmul<T>(a, b);
    auto result = memory::detail::ArrayAccess::output<T>(shape);
    if constexpr (ComplexScalar<T>)
        result.data()[0] = op == Operation::vdot ? linalg::vdot<T>(a, b) : linalg::dot<T>(a, b);
    else
        result.data()[0] = linalg::dot<T>(a, b);
    return result;
}

HostArray host_collective(const TypedInstruction& step, const HostView& x, const HostView& y,
                          const Shape& shape) {
    if (step.compute == DType::boolean) {
        const bool every = step.instruction.op == Operation::all;
        const ReductionPlan plan(x.layout, step.axes, step.keepdims);
        auto result = memory::detail::ArrayAccess::output<Mask>(shape);
        plan.visit(1, [&](std::size_t row) {
            bool value = every;
            for (std::size_t i = 0; i < plan.length() && value == every; ++i)
                value = x.data[plan.base(row) + plan.offset(i)] != std::byte{};
            result.data()[row] = value ? Mask::yes : Mask::no;
        });
        return result;
    }
    switch (step.compute) {
        case DType::float32:
            return collect<float>(step, x, y, shape);
        case DType::float64:
            return collect<double>(step, x, y, shape);
        case DType::complex64:
            return collect<Complex<float>>(step, x, y, shape);
        case DType::complex128:
            return collect<Complex<double>>(step, x, y, shape);
        default:
            throw ShapeError("invalid collective type");
    }
}
} // namespace

std::vector<HostArray> execute(const Executable& exe, std::span<const HostView> inputs,
                               execution::Context ctx) {
    host::check_inputs(exe, inputs);
    if (exe.device() >= 0) return on_device(exe, inputs);
    return host::run(exe, inputs, ctx, nullptr);
}

std::vector<HostArray> host::run(const Executable& exe, std::span<const HostView> inputs,
                                 execution::Context ctx, const Prepared* prepared) {
    const auto& p = exe.program();
    const auto& s = exe.schedule();
    ctx.device = -1;
    execution::ScopedContext scope(ctx);
    // With one block exporting all its outputs in order there are no
    // compact intermediates, aliases or duplicate roots to materialize.
    // The usual dense program can borrow the input list itself.
    if (direct(exe)) {
        const auto& b = s.blocks.front();
        const auto& shape = s.shapes[b.outputs.front()];
        if (collective(b.kind)) {
            const auto& step = p.code()[s.order[b.begin]];
            const auto& ins = step.instruction;
            std::vector<HostArray> results;
            results.push_back(host_collective(step, inputs[ins.left],
                                              inputs[arity(ins.op) == 2 ? ins.right : ins.left], shape));
            return results;
        }
        if (prepared)
            return execute_tile(b, prepared->direct_inputs, ctx, shape, &*prepared->tiles.front());
        bool ordered = b.inputs.size() == inputs.size();
        for (std::size_t i = 0; ordered && i < inputs.size(); ++i) ordered = b.inputs[i] == i;
        if (ordered) return host::execute_tile(b, inputs, ctx, shape);
        std::vector<HostView> src;
        src.reserve(b.inputs.size());
        for (auto id : b.inputs) src.push_back(inputs[id]);
        return host::execute_tile(b, src, ctx, shape);
    }
    std::optional<StoragePlan> local;
    if (!prepared) local.emplace(host::storage(s, inputs));
    const auto& storage = prepared ? prepared->storage : *local;
    Registers owned(p.types().size());
    auto get = [&](std::size_t id) {
        if (id < inputs.size()) return inputs[id];
        auto view = std::visit([](auto& a) { return HostView(a.view()); }, *owned[id]);
        view.layout = storage.layouts[id];
        return view;
    };
    for (std::size_t index = 0; index < s.blocks.size(); ++index) {
        const auto& b = s.blocks[index];
        const auto& shape = storage.storage[b.outputs.front()];
        if (collective(b.kind)) {
            const auto& step = p.code()[s.order[b.begin]];
            const auto& ins = step.instruction;
            owned[b.outputs.front()] =
                host_collective(step, get(ins.left), get(arity(ins.op) == 2 ? ins.right : ins.left), shape);
        } else {
            std::vector<HostView> src;
            src.reserve(b.inputs.size());
            for (auto id : b.inputs) src.push_back(get(id));
            auto outputs = execute_tile(b, src, ctx, shape, prepared ? &*prepared->tiles[index] : nullptr);
            for (std::size_t i = 0; i < b.outputs.size(); ++i) owned[b.outputs[i]] = std::move(outputs[i]);
        }
        for (auto i : b.inputs)
            if (s.last_use[i] < b.end) owned[i].reset();
    }
    std::vector<HostArray> results;
    results.reserve(p.outputs().size());
    std::vector<std::size_t> refs(p.types().size());
    for (auto id : p.outputs()) ++refs[id];
    for (auto id : p.outputs()) {
        if (id < inputs.size())
            results.push_back(packed(inputs[id]));
        else if (--refs[id])
            results.push_back(*owned[id]);
        else
            results.push_back(std::move(*owned[id]));
    }
    return results;
}

std::vector<HostArray> execute(const TypedProgram& p, std::span<const HostView> inputs,
                               execution::Context ctx) {
    std::vector<Shape> shapes;
    for (const auto& v : inputs) shapes.push_back(v.layout.shape);
    auto exe = ctx.device >= 0 ? gpu::compile(ctx.device, p, std::move(shapes))
                               : Executable(p, std::move(shapes), {.split_precision = false});
    return execute(exe, inputs, ctx);
}

} // namespace radix::tensor
