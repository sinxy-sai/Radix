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
    if (!inputs_ || !std::all_of(types_.begin(), types_.end(), register_type))
        throw ShapeError("invalid typed program inputs");
}

std::string_view collective_issue(Operation op, DType t) {
    if (!collective(op)) return "unknown operation";
    if (op==Operation::all || op==Operation::any)
        return t==DType::boolean ? "" : "boolean mask required";
    if (t<DType::float32 || t>DType::complex128) return "floating computation required";
    if (t>=DType::complex64 && (op==Operation::reduce_min || op==Operation::reduce_max || op==Operation::matvec))
        return "real inputs required";
    return {};
}

DType collective_result(Operation op, DType t) {
    if (auto issue=collective_issue(op,t); !issue.empty()) throw ShapeError(issue.data());
    if (op==Operation::norm && t>=DType::complex64)
        return t==DType::complex64 ? DType::float32 : DType::float64;
    return t;
}

std::size_t TypedProgram::append(Instruction ins, DType compute, AxisList axes, bool keepdims) {
    if (ins.left >= types_.size() || !register_type(compute))
        throw ShapeError("invalid typed instruction");
    DType result = compute;
    if ((axes || keepdims) && (!collective(ins.op) || ins.op>=Operation::dot))
        throw ShapeError("only reductions accept axes");
    if (collective(ins.op)) {
        result = collective_result(ins.op,compute);
        if (types_[ins.left]!=compute || (arity(ins.op)==2 &&
            (ins.right>=types_.size() || types_[ins.right]!=compute)))
            throw ShapeError("invalid array operand type");
    } else if (ins.op == Operation::scale_exponent) {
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
    code_.push_back({ins, compute, std::move(axes),keepdims});
    types_.push_back(result);
    return types_.size()-1;
}

void TypedProgram::output(std::size_t reg) {
    if (reg >= types_.size()) throw ShapeError("invalid output register");
    outputs_.push_back(reg);
}

Program::Program(std::size_t count, std::vector<Instruction> code)
    : inputs_(count), code_(std::move(code)) {
    if (!count || code_.empty())
        throw ShapeError("expression requires inputs and operations");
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

// The original homogeneous bytecode is now only a frontend. Both backends
// consume exactly the same explicit conversions, including wide exponents.
TypedProgram Program::typed(DType type) const {
    if (type<DType::float32 || type>DType::complex128)
        throw std::invalid_argument("invalid expression computation type");
    validate_domain(type>=DType::complex64);
    TypedProgram plan(std::vector<DType>(inputs_,type));
    std::vector<std::size_t> regs;
    for (std::size_t i=0; i<inputs_; ++i) regs.push_back(i);
    auto cast = [&](std::size_t reg,DType t) {
        return plan.types()[reg]==t ? reg : plan.append({Operation::cast,reg,0},t);
    };
    for (const auto& ins : code_) {
        const auto& spec = info(ins.op);
        const auto compute = spec.rule==ResultRule::logical ? DType::boolean : type;
        const auto sig = signature(ins.op,compute);
        const auto x = cast(regs[ins.left],sig.operands[0]);
        auto y = x;
        if (spec.arity>1) {
            const auto rhs = regs[ins.right];
            const auto t = plan.types()[rhs];
            // The homogeneous API stores even integer exponents in floating
            // registers. A normal cast can turn a large positive power negative.
            y = spec.rule==ResultRule::scale && (t==DType::float32 || t==DType::float64)
                ? plan.append({Operation::scale_exponent,rhs,0},DType::int32)
                : cast(rhs,sig.operands[1]);
        }
        const auto z = spec.arity>2 ? cast(regs[ins.third],sig.operands[2]) : x;
        regs.push_back(plan.append({ins.op,x,y,z},compute));
    }
    plan.output(cast(regs.back(),type));
    return plan;
}

}  // namespace radix::tensor
