#include "registers.hpp"
#include "steps.hpp"
#include "arithmetic/predicates.hpp"
#include <radix/core/iterator.hpp>

namespace radix::tensor::host {
namespace {

template <class T, class U> T convert_value(U value) {
    if constexpr (std::same_as<T, U>)
        return value;
    else if constexpr (std::same_as<T, Mask>)
        return value != U{} ? Mask::yes : Mask::no;
    else if constexpr (std::same_as<U, Mask>)
        return T(value != Mask::no);
    else if constexpr (std::same_as<T, std::int32_t>) {
        auto x = std::real(value);
        return x >= -2147483648. && x < 2147483648. ? static_cast<T>(x) : std::numeric_limits<T>::min();
    } else if constexpr (Real<T>)
        return static_cast<T>(std::real(value));
    else if constexpr (std::is_arithmetic_v<U>)
        return T(static_cast<typename T::value_type>(value));
    else
        return static_cast<T>(value);
}

template <Scalar T>
void run_pair(Operation first, const Instruction& ins, const Registers& regs, std::size_t n,
              const Write& primary, const Write& secondary) {
    const auto x = read<T>(regs, ins.left, n);
    auto a = std::get<std::span<T>>(primary).first(n);
    if constexpr (Real<T>) {
        if (first == Operation::mantissa) {
            auto e = std::get<std::span<std::int32_t>>(secondary).first(n);
            return elementary::frexp_into<T>(x, a, e);
        }
    }
    auto b = std::get<std::span<T>>(secondary).first(n);
    if constexpr (Real<T>) {
        if (first == Operation::fractional) return elementary::modf_into<T>(x, a, b);
        if (first == Operation::floor_divide)
            return arithmetic::divmod_into<T>(x, read<T>(regs, ins.right, n), a, b);
    }
    elementary::sincos_into<T>(x, a, b);
}

template <Storage T> void run(const Instruction& ins, const Registers& regs, std::span<T> dst) {
    const auto n = dst.size();
    const auto op = ins.op;
    if (conversion(op)) {
        std::visit(
            [&](const auto& src) {
                for (std::size_t i = 0; i < n; ++i) {
                    auto v = src.data()[i];
                    if constexpr (Real<decltype(v)> && std::same_as<T, std::int32_t>) {
                        if (op == Operation::scale_exponent) {
                            if (std::isnan(v)) throw std::invalid_argument("invalid exponent");
                            v = std::clamp(v, decltype(v)(-4096), decltype(v)(4096));
                        }
                    }
                    dst[i] = convert_value<T>(v);
                }
            },
            regs[ins.left].src);
        return;
    }
    if (op == Operation::where) {
        auto mask = read<Mask>(regs, ins.left, n);
        auto yes = read<T>(regs, ins.right, n), no = read<T>(regs, ins.third, n);
        if constexpr (Scalar<T>)
            arithmetic::where_into(mask, yes, no, dst);
        else
            for (std::size_t i = 0; i < n; ++i) dst[i] = mask[i] == Mask::yes ? yes[i] : no[i];
        return;
    }
    if constexpr (std::same_as<T, Mask>) {
        if (info(op).rule == ResultRule::logical) {
            auto a = read<Mask>(regs, ins.left, n);
            auto b = arity(op) == 1 ? a : read<Mask>(regs, ins.right, n);
            return arithmetic::detail::logical(op, std::as_bytes(a), std::as_bytes(b),
                                               std::as_writable_bytes(dst));
        }
    }
    if constexpr (Real<T>) {
        if (op == Operation::ldexp) {
            auto x = read<T>(regs, ins.left, n);
            auto exp = read<std::int32_t>(regs, ins.right, n);
            return elementary::ldexp_into(x, exp, dst);
        }
    }
    // The vector kernels are implementation details of a single instruction.
    // Different result types never change the storage of adjacent registers.
    std::visit(
        [&](const auto& src) {
            using U = std::remove_cvref_t<decltype(*src.data())>;
            if constexpr (Scalar<U>) {
                const auto a = src.first(n);
                const auto b = arity(op) > 1 ? read<U>(regs, ins.right, n) : a;
                const auto c = arity(op) > 2 ? read<U>(regs, ins.third, n) : a;
                if constexpr (std::same_as<T, U>) {
                    step(op, a, b, dst, c);
                } else if constexpr (std::same_as<T, Mask>) {
                    arithmetic::detail::compare(op, a, b, std::as_writable_bytes(dst));
                } else if constexpr (std::same_as<T, std::int32_t> && Real<U>) {
                    for (std::size_t i = 0; i < n; ++i) dst[i] = elementary::frexp(a[i]).second;
                } else if constexpr (Real<T> && std::same_as<U, std::complex<T>>) {
                    detail::complex_component(op, a, dst);
                } else
                    throw ShapeError("invalid operation result type");
            } else
                throw ShapeError("invalid arithmetic register");
        },
        regs[ins.left].src);
}

constexpr std::size_t tile_size = 2048;

// A single contiguous real operation needs no temporary registers. A
// multiply followed by a single read on the left of an add can use the
// two-rounding ternary kernel, preserving operand order and signed zeros.
std::optional<Instruction> direct_step(const TypedProgram& p, std::span<const HostView> inputs,
                                       const IterationPlan& it, const TileCode* prepared) {
    if (prepared) {
        if (!prepared->dense || prepared->steps.size() != 1) return {};
        const auto& op = prepared->steps.front();
        if (op.secondary != std::dynamic_extent || conversion(op.instruction.op)) return {};
        return op.instruction;
    }
    // One-shot calls need not compile a register plan for a single step.
    const auto& code = p.code();
    if (code.empty() || code.size() > 2 || it.blocks() != 1) return {};
    auto ins = code[0].instruction;
    if (code.size() == 2 && !combine_product(ins, code[1].instruction, inputs.size())) return {};
    if (conversion(ins.op) || ins.op == Operation::where || ins.op == Operation::ldexp) return {};
    const auto type = p.types()[p.outputs().front()];
    if (type != DType::float32 && type != DType::float64) return {};
    for (std::size_t i = 0; i < inputs.size(); ++i)
        if (inputs[i].type != type || !borrow(type, &inputs[i], it.step(i))) return {};
    return ins;
}

template <Real T>
void contiguous(const Instruction& ins, std::span<const HostView> inputs, std::span<T> output,
                execution::Context ctx, std::size_t workers) {
    const auto count = arity(ins.op);
    const auto vector = [&](std::size_t i) {
        return VectorView<T>(reinterpret_cast<const T*>(inputs[i].data), output.size());
    };
    const auto a = vector(ins.left), b = count >= 2 ? vector(ins.right) : a,
               c = count == 3 ? vector(ins.third) : a;
    if (workers == 1) {
        step(ins.op, a, b, output, c);
    } else {
        // Split on the same tile boundaries as the register interpreter.
        const auto chunks = 1 + (output.size() - 1) / tile_size;
        const auto boundary = [&](std::size_t i) {
            return tile_size * ((chunks / workers) * i + std::min(i, chunks % workers));
        };
        execution::parallel_for(workers, workers, [&](std::size_t i) {
            execution::ScopedContext scope(ctx);
            const auto first = boundary(i);
            const auto end = std::min(output.size(), boundary(i + 1));
            const auto n = end - first;
            step(ins.op, a.subspan(first, n), b.subspan(first, n), output.subspan(first, n),
                 c.subspan(first, n));
        });
    }
}

void evaluate_tiles(const Block& block, std::span<const HostView> inputs, const IterationPlan& it,
                    execution::Context ctx, std::size_t workers, const TileOutputs& results,
                    const TileCode* prepared) {
    const auto& p = *block.kernel;
    std::optional<TileCode> local;
    if (!prepared) local.emplace(compile_tile(block, it, inputs));
    const auto& code = prepared ? *prepared : *local;
    const auto tile = std::min(it.width(), tile_size);
    const auto chunks = 1 + (it.width() - 1) / tile;
    const auto tasks = it.blocks() * chunks;
    execution::parallel_for(workers, workers, [&](std::size_t worker) {
        execution::ScopedContext scope(ctx);
        Tile scratch(p, code, tile);
        for (auto task = worker; task < tasks; task += workers) {
            const auto row = task / chunks, start = (task % chunks) * tile;
            const auto n = std::min(tile, it.width() - start);
            const auto& regs = scratch.bind(it, inputs, p, results, row, start, n);
            for (const auto& op : code.steps) {
                const auto& ins = op.instruction;
                const auto& primary = regs[op.destination].dst;
                if (op.secondary == std::dynamic_extent) {
                    std::visit([&](auto dst) { run(ins, regs, dst.first(n)); }, primary);
                    continue;
                }
                const auto& secondary = regs[op.secondary].dst;
                storage_type(p.types()[ins.left], [&]<Storage T> {
                    if constexpr (Scalar<T>)
                        run_pair<T>(ins.op, ins, regs, n, primary, secondary);
                    else
                        throw ShapeError("invalid paired instruction");
                });
            }
        }
    });
}

} // namespace

bool write_contiguous(const Block& block, std::span<const HostView> inputs, const TilePlan& plan, DType type,
                      std::span<std::byte> output, execution::Context ctx) {
    const auto& it = plan.iteration;
    if (!plan.code.dense) return false;
    const auto n = it.width();
    const auto workers = ctx.participants(n, 1 + (n - 1) / tile_size);
    ctx.device = -1;
    execution::ScopedContext scope(ctx);
    const auto write = [&]<Real T>() {
        std::span<T> dst{reinterpret_cast<T*>(output.data()), n};
        const auto direct = direct_step(*block.kernel, inputs, it, &plan.code);
        // Stage partial overlaps across the entire range, even when the
        // intersecting elements are handled by different tile workers.
        for (const auto& input : inputs) {
            const auto* data = reinterpret_cast<const T*>(input.data);
            if (direct && data == dst.data()) continue;
            if (memory::overlaps(VectorView<T>(data, n), dst)) return false;
        }
        if (direct)
            contiguous(*direct, inputs, dst, ctx, workers);
        else
            evaluate_tiles(block, inputs, it, ctx, workers, {{}, dst}, &plan.code);
        return true;
    };
    return type == DType::float32 ? write.template operator()<float>() : write.template operator()<double>();
}

std::vector<HostArray> execute_tile(const Block& block, std::span<const HostView> inputs,
                                    execution::Context ctx, const Shape& shape, const TilePlan* prepared) {
    const auto& p = *block.kernel;
    std::optional<IterationPlan> local;
    if (!prepared)
        local.emplace(iteration(block, shape,
                                [&](std::size_t i) -> const Strides& { return inputs[i].layout.strides; }));
    const auto& it = prepared ? prepared->iteration : *local;
    std::vector<HostArray> results;
    results.reserve(p.outputs().size());
    for (auto id : p.outputs()) results.push_back(allocate(p.types()[id], shape));
    if (!it.blocks()) return results;
    const auto tasks = it.blocks() * (1 + (it.width() - 1) / tile_size);
    const auto workers = ctx.participants(element_count(shape), tasks);
    const auto* code = prepared ? &prepared->code : nullptr;
    if (results.size() == 1 && p.code().size() <= 2) {
        if (const auto direct = direct_step(p, inputs, it, code)) {
            if (auto* f = std::get_if<Array<float>>(&results.front()))
                contiguous(*direct, inputs, f->span(), ctx, workers);
            else
                contiguous(*direct, inputs, std::get<Array<double>>(results.front()).span(), ctx, workers);
            return results;
        }
    }
    evaluate_tiles(block, inputs, it, ctx, workers, {results}, code);
    return results;
}

} // namespace radix::tensor::host
