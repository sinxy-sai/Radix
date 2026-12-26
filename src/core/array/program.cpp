#include <radix/core/program.hpp>
#include <radix/core/error.hpp>
#include <utility>
#include <algorithm>

namespace radix::tensor {

namespace {
bool register_type(DType t) {
    return t == DType::boolean || t == DType::int32 || (t >= DType::float32 && t <= DType::complex128);
}
}

TypedProgram::TypedProgram(std::vector<DType> inputs) : inputs_(inputs.size()), types_(std::move(inputs)) {
    if (!inputs_ || inputs_ > 64 || !std::all_of(types_.begin(), types_.end(), register_type))
        throw ShapeError("invalid typed program inputs");
}

std::size_t TypedProgram::append(Instruction ins, DType compute) {
    if (code_.size() >= 256 || ins.left >= types_.size() || !register_type(compute))
        throw ShapeError("invalid typed instruction");
    DType result = compute;
    if (ins.op == Operation::scale_exponent) {
        if (compute != DType::int32 || (types_[ins.left] != DType::float32 && types_[ins.left] != DType::float64))
            throw ShapeError("invalid scale exponent conversion");
    } else if (ins.op != Operation::cast) {
        if (ins.op < Operation::add || ins.op >= Operation::count) throw ShapeError("invalid opcode");
        const auto spec = signature(ins.op, compute);
        const std::array operands{ins.left, ins.right, ins.third};
        for (unsigned i = 0; i < info(ins.op).arity; ++i)
            if (operands[i] >= types_.size() || types_[operands[i]] != spec.operands[i])
                throw ShapeError("invalid operand register or type");
        result = spec.result;
    }
    code_.push_back({ins, compute});
    types_.push_back(result);
    return types_.size()-1;
}

void TypedProgram::output(std::size_t reg) {
    if (reg >= types_.size() || outputs_.size() >= 64) throw ShapeError("invalid output register");
    outputs_.push_back(reg);
}

Program::Program(std::size_t count, std::vector<Instruction> code)
    : inputs_(count), code_(std::move(code)) {
    if (!count || count > 64 || code_.empty() || code_.size() > 256)
        throw ShapeError("expression requires 1..64 inputs and 1..256 operations");
    for (auto op : code_) {
        if (op.op < Operation::add || op.op >= Operation::count || op.left >= count ||
            op.right >= count || op.third >= count)
            throw ShapeError("invalid expression instruction");
        ++count;
    }
}

void Program::validate_domain(bool complex) const {
    for (auto ins : code_) {
        const auto& spec = info(ins.op);
        if (spec.domain == (complex ? Domain::real : Domain::complex))
            throw std::invalid_argument("unsupported operation for computation type");
    }
}

bool Program::multiply_add() const noexcept {
    return code_.size() == 2 && code_[0].op == Operation::multiply && code_[1].op == Operation::add &&
           code_[1].left == inputs_ && code_[1].right < inputs_;
}

}  // namespace radix::tensor
