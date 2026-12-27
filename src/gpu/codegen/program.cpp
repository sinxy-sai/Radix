#include "kernel.hpp"
#include "math.hpp"
#include "complex_math.hpp"

namespace radix::gpu::source {
namespace {
const char* reg_type(DType t) {
    if (t == DType::boolean) return "unsigned char";
    if (t == DType::int32) return "int";
    return complex_type(t) ? "pair_t" : "real";
}

void convert_register(Kernel& out, const std::string& value, DType from, DType to) {
    auto x = value + (complex_type(from) ? ".x" : "");
    if (from == DType::boolean) x = "(" + value + "!=0)";
    if (from == to)
        out << value;
    else if (to == DType::boolean)
        out << "(" << x << "!=0" << (complex_type(from) ? "||" + value + ".y!=0" : "") << ")";
    else if (complex_type(to))
        out << "pair_make((real)" << x << ",(real)0)";
    else if (to == DType::int32 && from != DType::boolean)
        out << "(" << x << ">=-2147483648.0f && " << x << "<2147483648.0f)?(int)" << x << ":(-2147483647-1)";
    else
        out << "(" << reg_type(to) << ")" << x;
}
} // namespace

KernelCode program(ApiKind api, const tensor::TypedProgram& p, std::span<const View> arrays,
                   std::span<const View> outputs) {
    using tensor::Operation;
    const auto& shape = outputs.front().shape();
    bool wide = false, single = false, pairs = false, reals = false;
    for (auto type : p.types()) {
        wide |= wide_type(type);
        single |= type == DType::float32 || type == DType::complex64;
        pairs |= complex_type(type);
        reals |= type == DType::float32 || type == DType::float64;
    }
    if (wide && single) throw ShapeError("split the kernel at a component precision change");
    Kernel out(api, wide ? DType::float64 : DType::float32);
    out << out.lang.math;
    if (reals) out << out.lang.arithmetic;
    if (wide)
        out << "#define RDX_PI 3.14159265358979323846\n#define RDX_LN2 0.6931471805599453\n#define RDX_LN10 "
               "2.302585092994046\n";
    else
        out << "#define RDX_PI 3.14159265358979323846f\n#define RDX_LN2 0.6931471805599453f\n#define "
               "RDX_LN10 2.302585092994046f\n";
    out.representation(wide);
    out << scale_ops;
    if (pairs) emit_complex_ops(out, wide, p);
    if (reals) out << real_ops;
    out.begin();
    for (std::size_t i = 0; i < arrays.size(); ++i)
        out.arg(std::string("const ") + reg_type(arrays[i].dtype()) + " *x" + std::to_string(i));
    for (std::size_t i = 0; i < outputs.size(); ++i)
        out.arg(std::string(reg_type(outputs[i].dtype())) + " *dst" + std::to_string(i));
    out.body(element_count(shape));
    for (std::size_t j = 0; j < arrays.size(); ++j)
        out << reg_type(arrays[j].dtype()) << " v" << j << "=x" << j << "[" << address(out, arrays[j])
            << "];\n";
    auto next = arrays.size();
    for (const auto& step : p.code()) {
        const auto& ins = step.instruction;
        const auto compute = step.compute;
        const auto op = ins.op;
        const bool complex = complex_type(compute);
        const auto x = "v" + std::to_string(ins.left), y = "v" + std::to_string(ins.right);
        const auto z = "v" + std::to_string(ins.third);
        out << reg_type(p.types()[next]) << " v" << next << "=";
        ++next;
        if (tensor::conversion(op)) {
            if (op == Operation::scale_exponent)
                out << "rdx_scale_exponent(" << x << ")";
            else
                convert_register(out, x, p.types()[ins.left], compute);
            out << ";\n";
            continue;
        }
        const auto& spec = tensor::info(op);
        if (spec.rule == tensor::ResultRule::predicate || spec.rule == tensor::ResultRule::logical) {
            out << "(";
            switch (op) {
                case Operation::isfinite:
                case Operation::isinf:
                case Operation::isnan:
                    if (complex)
                        out << spec.name << "(" << x << ".x)" << (op == Operation::isfinite ? "&&" : "||")
                            << spec.name << "(" << x << ".y)";
                    else
                        out << spec.name << "(" << x << ")";
                    break;
                case Operation::signbit:
                    out << "copysign((real)1," << x << ")<0";
                    break;
                case Operation::equal:
                case Operation::not_equal:
                    if (op == Operation::not_equal) out << "!";
                    if (complex)
                        out << "(" << x << ".x==" << y << ".x&&" << x << ".y==" << y << ".y)";
                    else
                        out << "(" << x << "==" << y << ")";
                    break;
                case Operation::less:
                    out << x << "<" << y;
                    break;
                case Operation::less_equal:
                    out << x << "<=" << y;
                    break;
                case Operation::greater:
                    out << x << ">" << y;
                    break;
                case Operation::greater_equal:
                    out << x << ">=" << y;
                    break;
                case Operation::logical_and:
                    out << x << "!=0&&" << y << "!=0";
                    break;
                case Operation::logical_or:
                    out << x << "!=0||" << y << "!=0";
                    break;
                case Operation::logical_xor:
                    out << "(" << x << "!=0)!=(" << y << "!=0)";
                    break;
                case Operation::logical_not:
                    out << x << "==0";
                    break;
                default:
                    throw std::invalid_argument("unknown predicate");
            }
            out << ")";
        } else if (op == Operation::where) {
            out << x << "!=0?" << y << ":" << z;
        } else if (complex) {
            switch (op) {
                case Operation::real:
                    out << x << ".x";
                    break;
                case Operation::imag:
                    out << x << ".y";
                    break;
                case Operation::angle:
                case Operation::magnitude:
                    out << (op == Operation::angle ? "atan2" : "hypot") << "(" << x << ".y," << x << ".x)";
                    break;
                default: {
                    auto name = spec.name;
                    if (op == Operation::subtract) name = "sub";
                    if (op == Operation::multiply) name = "mul";
                    if (op == Operation::divide) name = "div";
                    if (op == Operation::negate) name = "neg";
                    out << "cx_" << name << "(" << x;
                    if (spec.arity == 2) out << "," << y;
                    out << ")";
                }
            }
        } else if (const auto emit = out.lang.replacement(op)) {
            emit(out, op, x, y, z);
        } else if (op <= Operation::divide)
            out << x << "+-*/"[static_cast<unsigned>(op)] << y;
        else if (op == Operation::negate)
            out << "-" << x;
        else if (op == Operation::conj)
            out << x;
        else if (op == Operation::multiply_add)
            out << "(" << x << "*" << y << ")+" << z;
        else {
            if (op == Operation::log1p || op == Operation::expm1) out << x << "==(real)0?" << x << ":";
            if (spec.real_symbol.empty()) throw std::invalid_argument("missing real lowering");
            out << spec.real_symbol << "(" << x;
            if (spec.arity >= 2) out << "," << y;
            if (spec.arity == 3) out << "," << z;
            out << ")";
        }
        out << ";\n";
    }
    for (std::size_t i = 0; i < outputs.size(); ++i)
        out << "dst" << i << "[" << address(out, outputs[i]) << "]=v" << p.outputs()[i] << ";\n";
    out << "}";
    return out.finish();
}

} // namespace radix::gpu::source
