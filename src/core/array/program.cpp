#include <radix/core/program.hpp>
#include <radix/core/error.hpp>
#include <utility>

namespace radix::tensor {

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
