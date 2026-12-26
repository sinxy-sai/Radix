#pragma once

#include <cstddef>
#include <vector>
#include <array>
#include <string_view>

namespace radix::tensor {

enum class Operation { add, subtract, multiply, divide, negate, sqrt, exp, log, sin, cos, conj,
                       exp2, expm1, log2, log10, log1p, tan, asin, acos, atan, pow, atan2 };

inline constexpr std::array<std::string_view, 22> operation_names{
    "add","subtract","multiply","divide","negate","sqrt","exp","log","sin","cos","conj",
    "exp2","expm1","log2","log10","log1p","tan","asin","acos","atan","pow","atan2"
};
static_assert(operation_names.size() == static_cast<unsigned>(Operation::atan2)+1);

constexpr bool binary(Operation op) {
    return op <= Operation::divide || op == Operation::pow || op == Operation::atan2;
}

struct Instruction {
    Operation op;
    std::size_t left, right;
};

// Inputs occupy [0, inputs); subsequent registers are assigned in program order.
class Program {
public:
    Program(std::size_t inputs, std::vector<Instruction> code);
    [[nodiscard]] const std::vector<Instruction>& code() const noexcept { return code_; }
    [[nodiscard]] std::size_t inputs() const noexcept { return inputs_; }
    [[nodiscard]] bool multiply_add() const noexcept;
private:
    std::size_t inputs_;
    std::vector<Instruction> code_;
};

}  // namespace radix::tensor
