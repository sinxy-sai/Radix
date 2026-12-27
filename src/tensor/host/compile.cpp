#include "tile.hpp"

namespace radix::tensor::host {
namespace {

// Preserve the program's register order and last-use information. Only
// pair adjacent operations with identical inputs and matching operand types.
struct Pair {
    Operation first = Operation::none;
    bool reverse = false;
};

Pair match(const Instruction& a, const Instruction& b) noexcept {
    using Op = Operation;
    if (a.left != b.left) return {};
    const auto test = [&](Op first, Op second) {
        return (a.op == first && b.op == second) || (a.op == second && b.op == first);
    };
    if (test(Op::sin, Op::cos)) return {Op::sin, a.op == Op::cos};
    if (test(Op::fractional, Op::integral)) return {Op::fractional, a.op == Op::integral};
    if (test(Op::mantissa, Op::exponent)) return {Op::mantissa, a.op == Op::exponent};
    if (test(Op::floor_divide, Op::remainder) && a.right == b.right)
        return {Op::floor_divide, a.op == Op::remainder};
    return {};
}

} // namespace

// A destination can reuse a buffer only after its last read, never
// during the instruction that consumes it. Record slots instead of
// addresses so every worker can use the same assignment.
TileCode compile_tile(const Block& block, const IterationPlan& it, std::span<const HostView> inputs,
                      std::span<const std::size_t> ids) {
    TileCode code;
    if (!it.blocks()) return code;
    const auto& p = *block.kernel;
    auto& slot = code.slot;
    slot.resize(p.types().size(), TileCode::external);
    std::array<std::vector<std::size_t>, std::variant_size_v<Read>> free;
    auto index = [&](std::size_t id) {
        return storage_type(p.types()[id], []<Storage T> { return type_index<T>; });
    };
    auto acquire = [&](std::size_t id) {
        const auto type = index(id);
        auto& available = free[type];
        if (available.empty()) {
            slot[id] = code.counts[type]++;
        } else {
            slot[id] = available.back();
            available.pop_back();
        }
    };
    const auto result = p.types()[p.outputs().front()];
    code.dense =
        it.blocks() == 1 && p.outputs().size() == 1 && (result == DType::float32 || result == DType::float64);
    for (std::size_t id = 0; id < p.inputs(); ++id) {
        const auto source = ids.empty() ? id : ids[id];
        const auto* input = source < inputs.size() ? &inputs[source] : nullptr;
        if (!borrow(p.types()[id], input, it.step(id))) acquire(id);
        if (p.types()[id] != result || slot[id] != TileCode::external) code.dense = false;
    }
    code.steps.reserve(p.code().size());
    for (std::size_t i = 0; i < p.code().size(); ++i) {
        const auto id = p.inputs() + i;
        code.steps.push_back({p.code()[i].instruction, id});
        auto& step = code.steps.back();
        auto& ins = step.instruction;
        if (ins.op == Operation::scale_exponent) code.dense = false;
        if (i + 1 < p.code().size()) {
            const auto& next = p.code()[i + 1].instruction;
            const auto type = p.types()[id];
            if ((type == DType::float32 || type == DType::float64) && block.last_use[id] == i + 1 &&
                combine_product(ins, next, id)) {
                step.destination = id + 1;
                ++i;
            } else if (const auto pair = match(ins, next); pair.first != Operation::none) {
                ins.op = pair.first;
                step.destination = id + pair.reverse;
                step.secondary = id + !pair.reverse;
                ++i;
            }
        }
        if (block.last_use[step.destination] != p.code().size()) acquire(step.destination);
        if (step.secondary != std::dynamic_extent && block.last_use[step.secondary] != p.code().size())
            acquire(step.secondary);

        // The operands of a combined step may have their last read in
        // either original instruction. Release each distinct slot once.
        const std::array args{ins.left, ins.right, ins.third};
        for (unsigned j = 0; j < arity(ins.op); ++j) {
            const auto a = args[j];
            if (block.last_use[a] > i || slot[a] == TileCode::external) continue;
            if ((j && a == args[0]) || (j == 2 && a == args[1])) continue;
            free[index(a)].push_back(slot[a]);
        }
    }
    return code;
}

} // namespace radix::tensor::host
