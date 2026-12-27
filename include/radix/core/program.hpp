#pragma once

#include <radix/core/precision.hpp>
#include <radix/core/strides.hpp>
#include <optional>
#include <array>
#include <cstddef>
#include <string_view>
#include <vector>

namespace radix::tensor {

// Single operation catalogue for validation, lowering, device code generation
// and the Python frontend. Masks and exponents have a separate storage type.
enum class Domain { real, complex, both };
enum class ResultRule { value, predicate, logical, select, component, exponent, scale };
enum class CpuGroup { scalar, basic, rounding, remainder, root, elementary, wide_float, short_math, ternary, fused, selection, mask };
enum class Frontend { internal, arithmetic_real, arithmetic, elementary };
struct OperationInfo {
    std::string_view name;
    unsigned arity;
    Domain domain;
    ResultRule rule;
    CpuGroup cpu;
    Frontend frontend;
    bool complex_api;
    std::string_view real_symbol;  // Empty for operators and structured lowering.
};

#define RADIX_OPERATIONS(X) \
    X(add, 2, both, value, basic, arithmetic_real, true, "") \
    X(subtract, 2, both, value, basic, arithmetic_real, true, "") \
    X(multiply, 2, both, value, basic, arithmetic_real, true, "") \
    X(divide, 2, both, value, basic, arithmetic_real, true, "") \
    X(negate, 1, both, value, selection, arithmetic, true, "") \
    X(sqrt, 1, both, value, root, elementary, true, "sqrt") \
    X(exp, 1, both, value, wide_float, elementary, true, "exp") \
    X(log, 1, both, value, short_math, elementary, true, "log") \
    X(sin, 1, both, value, wide_float, elementary, true, "sin") \
    X(cos, 1, both, value, wide_float, elementary, true, "cos") \
    X(conj, 1, both, value, scalar, internal, true, "") \
    X(exp2, 1, both, value, wide_float, elementary, true, "exp2") \
    X(expm1, 1, both, value, wide_float, elementary, true, "expm1") \
    X(log2, 1, both, value, wide_float, elementary, true, "log2") \
    X(log10, 1, both, value, wide_float, elementary, true, "log10") \
    X(log1p, 1, both, value, wide_float, elementary, true, "log1p") \
    X(tan, 1, both, value, wide_float, elementary, true, "tan") \
    X(asin, 1, both, value, wide_float, elementary, true, "asin") \
    X(acos, 1, both, value, short_math, elementary, true, "acos") \
    X(atan, 1, both, value, short_math, elementary, true, "atan") \
    X(pow, 2, both, value, wide_float, elementary, true, "pow") \
    X(atan2, 2, real, value, wide_float, elementary, false, "atan2") \
    X(abs, 1, real, value, rounding, arithmetic_real, false, "fabs") \
    X(trunc, 1, real, value, rounding, arithmetic_real, false, "trunc") \
    X(floor, 1, real, value, rounding, arithmetic_real, false, "floor") \
    X(ceil, 1, real, value, rounding, arithmetic_real, false, "ceil") \
    X(round, 1, real, value, basic, arithmetic_real, false, "round") \
    X(rint, 1, real, value, selection, arithmetic, false, "rdx_rint") \
    X(fmod, 2, real, value, remainder, arithmetic_real, false, "fmod") \
    X(floor_divide, 2, real, value, remainder, arithmetic, false, "rdx_floor_divide") \
    X(remainder, 2, real, value, remainder, arithmetic, false, "rdx_remainder") \
    X(ieee_remainder, 2, real, value, remainder, arithmetic, false, "remainder") \
    X(copysign, 2, real, value, selection, arithmetic, false, "copysign") \
    X(nextafter, 2, real, value, selection, arithmetic, false, "nextafter") \
    X(minimum, 2, real, value, selection, arithmetic, false, "rdx_minimum") \
    X(maximum, 2, real, value, selection, arithmetic, false, "rdx_maximum") \
    X(fmin, 2, real, value, selection, arithmetic, false, "rdx_fmin") \
    X(fmax, 2, real, value, selection, arithmetic, false, "rdx_fmax") \
    X(hypot, 2, real, value, elementary, elementary, false, "hypot") \
    X(multiply_add, 3, real, value, ternary, arithmetic_real, false, "") \
    X(fma, 3, real, value, fused, arithmetic, false, "fma") \
    X(clip, 3, real, value, selection, arithmetic, false, "rdx_clip") \
    X(isfinite, 1, both, predicate, selection, arithmetic, false, "") \
    X(isnan, 1, both, predicate, selection, arithmetic, false, "") \
    X(isinf, 1, both, predicate, selection, arithmetic, false, "") \
    X(signbit, 1, real, predicate, selection, arithmetic, false, "") \
    X(equal, 2, both, predicate, selection, arithmetic, false, "") \
    X(not_equal, 2, both, predicate, selection, arithmetic, false, "") \
    X(less, 2, real, predicate, selection, arithmetic, false, "") \
    X(less_equal, 2, real, predicate, selection, arithmetic, false, "") \
    X(greater, 2, real, predicate, selection, arithmetic, false, "") \
    X(greater_equal, 2, real, predicate, selection, arithmetic, false, "") \
    X(logical_and, 2, real, logical, mask, arithmetic, false, "") \
    X(logical_or, 2, real, logical, mask, arithmetic, false, "") \
    X(logical_xor, 2, real, logical, mask, arithmetic, false, "") \
    X(logical_not, 1, real, logical, mask, arithmetic, false, "") \
    X(where, 3, both, select, selection, arithmetic, false, "") \
    X(sinh, 1, both, value, wide_float, elementary, true, "sinh") \
    X(cosh, 1, both, value, wide_float, elementary, true, "cosh") \
    X(tanh, 1, both, value, wide_float, elementary, true, "tanh") \
    X(asinh, 1, both, value, elementary, elementary, true, "asinh") \
    X(acosh, 1, both, value, elementary, elementary, true, "acosh") \
    X(atanh, 1, both, value, elementary, elementary, true, "atanh") \
    X(cbrt, 1, real, value, elementary, elementary, false, "cbrt") \
    X(sinpi, 1, real, value, wide_float, elementary, false, "rdx_sinpi") \
    X(cospi, 1, real, value, wide_float, elementary, false, "rdx_cospi") \
    X(mantissa, 1, real, value, scalar, internal, false, "rdx_mantissa") \
    X(fractional, 1, real, value, scalar, internal, false, "rdx_fractional") \
    X(integral, 1, real, value, scalar, internal, false, "rdx_integral") \
    X(exponent, 1, real, exponent, scalar, internal, false, "rdx_exponent") \
    X(ldexp, 2, real, scale, selection, elementary, false, "rdx_ldexp") \
    X(real, 1, complex, component, scalar, internal, true, "") \
    X(imag, 1, complex, component, scalar, internal, true, "") \
    X(magnitude, 1, complex, component, scalar, internal, false, "") \
    X(angle, 1, complex, component, scalar, internal, true, "")

#define RADIX_ENUM(name, arity, domain, rule, cpu, api, cx, symbol) name,
// Internal conversions follow the public operation catalogue. A scale exponent
// saturates before int32 conversion, unlike an ordinary explicit cast.
enum class Operation { RADIX_OPERATIONS(RADIX_ENUM) count, none = count, cast, scale_exponent,
    sum, mean, prod, reduce_min, reduce_max, norm, all, any, dot, vdot, matvec, vecmat, matmul };
inline constexpr std::array<std::string_view,13> collective_names{
    "sum","mean","prod","min","max","norm","all","any","dot","vdot","matvec","vecmat","matmul"};
constexpr bool matrix_product(Operation op) { return op>=Operation::matvec && op<=Operation::matmul; }
constexpr bool collective(Operation op) { return op>=Operation::sum && op<=Operation::matmul; }
constexpr std::string_view collective_name(Operation op) {
    return collective_names.at(static_cast<unsigned>(op)-static_cast<unsigned>(Operation::sum));
}
constexpr Operation collective_op(std::string_view name) {
    for (unsigned i=0; i<collective_names.size(); ++i)
        if (collective_names[i]==name) return static_cast<Operation>(i+static_cast<unsigned>(Operation::sum));
    return Operation::none;
}
constexpr bool register_type(DType t) {
    return t == DType::boolean || t == DType::int32 || (t >= DType::float32 && t <= DType::complex128);
}
using AxisList = std::optional<std::vector<std::ptrdiff_t>>;
[[nodiscard]] Shape collective_shape(Operation op, const Shape& a, const Shape& b,
                                     const AxisList& axes, bool keep);
[[nodiscard]] std::string_view collective_issue(Operation op, DType compute);
[[nodiscard]] DType collective_result(Operation op, DType compute);
constexpr bool conversion(Operation op) {
    return op == Operation::cast || op == Operation::scale_exponent;
}
#undef RADIX_ENUM
#define RADIX_INFO(name, arity, domain, rule, cpu, api, cx, symbol) OperationInfo{#name, arity, Domain::domain, ResultRule::rule, CpuGroup::cpu, Frontend::api, cx, symbol},
inline constexpr std::array operations{RADIX_OPERATIONS(RADIX_INFO)};
#undef RADIX_INFO
#undef RADIX_OPERATIONS

constexpr const OperationInfo& info(Operation op) { return operations.at(static_cast<unsigned>(op)); }
inline constexpr auto operation_names = [] {
    std::array<std::string_view, operations.size()> names{};
    for (std::size_t i=0; i<names.size(); ++i) names[i] = operations[i].name;
    return names;
}();
constexpr Operation operation(std::string_view name) noexcept {
    for (std::size_t i = 0; i < operations.size(); ++i)
        if (operations[i].name == name) return static_cast<Operation>(i);
    return Operation::none;
}

// Resolve public spellings only after applying the namespace domain.
constexpr Operation canonical_operation(std::string_view name, DType type) noexcept {
    if (name=="abs" && type>=DType::complex64) return Operation::magnitude;
    if (name=="scalbn") return Operation::ldexp;
    return operation(name);
}

constexpr bool binary(Operation op) { return info(op).arity == 2; }

struct Instruction {
    Operation op;
    std::size_t left, right, third{};
};

// Each register has a storage type. The operation's precision is independent
// of its result (e.g. isfinite, real, frexp). Conversions are explicit.
struct Signature {
    DType compute, result;
    std::array<DType,3> operands;
};
[[nodiscard]] constexpr Signature signature(Operation op, DType compute) {
    const auto& spec = info(op);
    const bool mask = compute == DType::boolean;
    const bool complex = compute >= DType::complex64;
    if (mask ? spec.rule != ResultRule::select && spec.rule != ResultRule::logical
             : compute < DType::float32 || compute > DType::complex128 || spec.rule == ResultRule::logical)
        throw std::invalid_argument("unsupported computation type");
    if (spec.domain == (complex ? Domain::real : Domain::complex))
        throw std::invalid_argument(complex ? "real inputs required" : "complex inputs required");
    Signature s{compute,compute,{compute,compute,compute}};
    switch (spec.rule) {
        case ResultRule::logical: case ResultRule::predicate: s.result = DType::boolean; break;
        case ResultRule::component:
            s.result = compute == DType::complex64 ? DType::float32 : DType::float64; break;
        case ResultRule::exponent: s.result = DType::int32; break;
        case ResultRule::scale: s.operands[1] = DType::int32; break;
        case ResultRule::select: s.operands[0] = DType::boolean; break;
        case ResultRule::value: break;
    }
    return s;
}

[[nodiscard]] constexpr Signature resolve(Operation op, std::span<const DType> types, bool complex_api = false) {
    const auto& spec = info(op);
    if (types.size() != spec.arity) throw std::invalid_argument("incorrect operation arity");
    if (spec.rule == ResultRule::select) {
        if (types[0] != DType::boolean) throw std::invalid_argument("where requires a boolean mask");
        types = types.subspan(1);
    }
    if (spec.rule == ResultRule::scale) {
        if (types[1] < DType::int8 || types[1] > DType::uint64)
            throw std::invalid_argument("ldexp requires an integer exponent");
        types = types.first(1);
    }
    bool masks = true;
    DType type = DType::float32;
    for (auto t : types) {
        masks &= t == DType::boolean;
        type = computation_type(type,t);
    }
    if (spec.rule == ResultRule::logical && !masks)
        throw std::invalid_argument("logical operations require boolean masks");
    if (masks && (spec.rule == ResultRule::logical || spec.rule == ResultRule::select))
        return signature(op, DType::boolean);
    if (masks && spec.rule == ResultRule::predicate) type = DType::float32;
    if (complex_api) type = computation_type(type, DType::complex64);
    return signature(op, type);
}

struct TypedInstruction {
    Instruction instruction;
    DType compute;
    AxisList axes{};
    bool keepdims{};
};

class TypedProgram {
public:
    explicit TypedProgram(std::vector<DType> inputs);
    std::size_t append(Instruction ins, DType compute, AxisList axes={}, bool keepdims=false);
    void output(std::size_t reg);
    [[nodiscard]] auto inputs() const noexcept { return inputs_; }
    [[nodiscard]] const auto& code() const noexcept { return code_; }
    [[nodiscard]] const auto& outputs() const noexcept { return outputs_; }
    [[nodiscard]] const auto& types() const noexcept { return types_; }
private:
    std::size_t inputs_;
    std::vector<DType> types_;
    std::vector<TypedInstruction> code_;
    std::vector<std::size_t> outputs_;
};

// The IR is independent of kernel argument limits. A block includes only the
// external operands and live results needed across its boundaries.
struct Limits {
    std::size_t buffers = 64, instructions = 256;
    bool split_precision = true;
};
struct Block {
    std::size_t begin{}, end{}; // half-open positions in ExecutionPlan::order
    std::vector<std::size_t> inputs, outputs;
    bool conversion{};
    Operation kind = Operation::none;
    // Block-local register numbering and lifetimes are compiled once.
    std::optional<TypedProgram> kernel;
    // One logical map for each distinct block input. Physical strides are
    // supplied at binding time, including negative and zero strides.
    std::vector<Strides> input_maps;
    [[nodiscard]] Strides map_input(std::size_t slot, const Strides& physical) const;
    std::vector<std::size_t> last_use;
};
struct ExecutionPlan {
    std::vector<Block> blocks;
    std::vector<std::size_t> order; // schedule position -> original instruction
    std::vector<Shape> shapes;
    // Operand strides in a dense logical register, including broadcast axes.
    std::vector<std::vector<Strides>> mappings;
    std::vector<std::size_t> last_use; // schedule position, code.size() for outputs
    std::vector<bool> needed;
    std::size_t peak_intermediates{};
};
// The same logical shape can be realized by different storage on every bind.
struct StoragePlan {
    std::vector<Layout> layouts;  // logical coordinates -> physical offsets
    std::vector<Shape> storage;   // physical iteration domain, per register
};
[[nodiscard]] Shape compact_shape(const Layout&);
[[nodiscard]] Layout stored_as(const Shape& logical, const Shape& storage);
[[nodiscard]] StoragePlan bind_storage(const ExecutionPlan&, std::span<const Layout> inputs);
[[nodiscard]] ExecutionPlan plan(const TypedProgram&, Limits limits = {});
[[nodiscard]] constexpr unsigned arity(Operation op) {
    if (collective(op)) return op>=Operation::dot ? 2u : 1u;
    return conversion(op) ? 1u : info(op).arity;
}

// Compiled programs own no buffers. Rebinding permits different origins
// and signed strides while preserving input shapes, types and device.
class Executable {
public:
    Executable(TypedProgram, std::vector<Shape> inputs, Limits, int device=-1);
    [[nodiscard]] const auto& program() const noexcept { return program_; }
    [[nodiscard]] const auto& schedule() const noexcept { return schedule_; }
    [[nodiscard]] int device() const noexcept { return device_; }
private:
    TypedProgram program_;
    ExecutionPlan schedule_;
    int device_;
};

// Inputs occupy [0, inputs); subsequent registers are assigned in program order.
class Program {
public:
    Program(std::size_t inputs, std::vector<Instruction> code);
    [[nodiscard]] const std::vector<Instruction>& code() const noexcept { return code_; }
    [[nodiscard]] std::size_t inputs() const noexcept { return inputs_; }
    [[nodiscard]] TypedProgram typed(DType storage) const;
    void validate_domain(bool complex) const;
private:
    std::size_t inputs_;
    std::vector<Instruction> code_;
};

}  // namespace radix::tensor
