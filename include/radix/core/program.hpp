#pragma once

#include <array>
#include <cstddef>
#include <string_view>
#include <vector>

namespace radix::tensor {

// Single operation catalogue for validation, lowering, device code generation
// and the Python frontend. Masks and exponents have a separate storage type.
enum class Domain { real, complex, both };
enum class ResultRule { value, predicate, logical, select, component, exponent, scale };
struct OperationInfo {
    std::string_view name;
    unsigned arity;
    Domain domain;
    ResultRule rule;
};

#define RADIX_OPERATIONS(X) \
    X(add, 2, both, value) \
    X(subtract, 2, both, value) \
    X(multiply, 2, both, value) \
    X(divide, 2, both, value) \
    X(negate, 1, both, value) \
    X(sqrt, 1, both, value) \
    X(exp, 1, both, value) \
    X(log, 1, both, value) \
    X(sin, 1, both, value) \
    X(cos, 1, both, value) \
    X(conj, 1, both, value) \
    X(exp2, 1, both, value) \
    X(expm1, 1, both, value) \
    X(log2, 1, both, value) \
    X(log10, 1, both, value) \
    X(log1p, 1, both, value) \
    X(tan, 1, both, value) \
    X(asin, 1, both, value) \
    X(acos, 1, both, value) \
    X(atan, 1, both, value) \
    X(pow, 2, both, value) \
    X(atan2, 2, real, value) \
    X(abs, 1, real, value) \
    X(trunc, 1, real, value) \
    X(floor, 1, real, value) \
    X(ceil, 1, real, value) \
    X(round, 1, real, value) \
    X(rint, 1, real, value) \
    X(fmod, 2, real, value) \
    X(floor_divide, 2, real, value) \
    X(remainder, 2, real, value) \
    X(ieee_remainder, 2, real, value) \
    X(copysign, 2, real, value) \
    X(nextafter, 2, real, value) \
    X(minimum, 2, real, value) \
    X(maximum, 2, real, value) \
    X(fmin, 2, real, value) \
    X(fmax, 2, real, value) \
    X(hypot, 2, real, value) \
    X(multiply_add, 3, real, value) \
    X(fma, 3, real, value) \
    X(clip, 3, real, value) \
    X(isfinite, 1, both, predicate) \
    X(isnan, 1, both, predicate) \
    X(isinf, 1, both, predicate) \
    X(signbit, 1, real, predicate) \
    X(equal, 2, both, predicate) \
    X(not_equal, 2, both, predicate) \
    X(less, 2, real, predicate) \
    X(less_equal, 2, real, predicate) \
    X(greater, 2, real, predicate) \
    X(greater_equal, 2, real, predicate) \
    X(logical_and, 2, real, logical) \
    X(logical_or, 2, real, logical) \
    X(logical_xor, 2, real, logical) \
    X(logical_not, 1, real, logical) \
    X(where, 3, both, select) \
    X(sinh, 1, both, value) \
    X(cosh, 1, both, value) \
    X(tanh, 1, both, value) \
    X(asinh, 1, both, value) \
    X(acosh, 1, both, value) \
    X(atanh, 1, both, value) \
    X(cbrt, 1, real, value) \
    X(sinpi, 1, real, value) \
    X(cospi, 1, real, value) \
    X(mantissa, 1, real, value) \
    X(fractional, 1, real, value) \
    X(integral, 1, real, value) \
    X(exponent, 1, real, exponent) \
    X(ldexp, 2, real, scale) \
    X(real, 1, complex, component) \
    X(imag, 1, complex, component) \
    X(magnitude, 1, complex, component) \
    X(angle, 1, complex, component)

#define RADIX_ENUM(name, arity, domain, rule) name,
enum class Operation { RADIX_OPERATIONS(RADIX_ENUM) count };
#undef RADIX_ENUM
#define RADIX_INFO(name, arity, domain, rule) OperationInfo{#name, arity, Domain::domain, ResultRule::rule},
inline constexpr std::array operations{RADIX_OPERATIONS(RADIX_INFO)};
#undef RADIX_INFO
#undef RADIX_OPERATIONS

constexpr const OperationInfo& info(Operation op) { return operations.at(static_cast<unsigned>(op)); }
inline constexpr auto operation_names = [] {
    std::array<std::string_view, operations.size()> names{};
    for (std::size_t i=0; i<names.size(); ++i) names[i] = operations[i].name;
    return names;
}();
constexpr bool binary(Operation op) { return info(op).arity == 2; }

struct Instruction {
    Operation op;
    std::size_t left, right, third{};
};

// Inputs occupy [0, inputs); subsequent registers are assigned in program order.
class Program {
public:
    Program(std::size_t inputs, std::vector<Instruction> code);
    [[nodiscard]] const std::vector<Instruction>& code() const noexcept { return code_; }
    [[nodiscard]] std::size_t inputs() const noexcept { return inputs_; }
    [[nodiscard]] bool multiply_add() const noexcept;
    void validate_domain(bool complex) const;
private:
    std::size_t inputs_;
    std::vector<Instruction> code_;
};

}  // namespace radix::tensor
