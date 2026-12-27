#include "kernel.hpp"

namespace radix::gpu::source {

// Read only one bounded logical page. Use integer words to preserve
// subnormals, signed zeros and all NaN bits across a host review.
KernelCode window(ApiKind api, DType type, const Layout& layout, std::size_t origin, std::size_t start,
                  std::size_t count, unsigned component, unsigned channels) {
    Kernel out(api, type);
    out.begin();
    out.arg("const unsigned* x");
    out.arg("unsigned* dst");
    out.body(count);
    const unsigned words = wide_type(type) ? 2u : 1u;
    out << "idx_t j=i+" << out.param(start) << ",pos=((" << out.param(origin) << "+" << out.index(layout, "j")
        << ")*" << (complex_type(type) ? 2 : 1) << "+" << out.param(component) << ")*" << words << ",base=i*"
        << channels * words << ";\n";
    for (unsigned w = 0; w < channels * words; ++w) out << "dst[base+" << w << "]=x[pos+" << w << "];";
    out << "}";
    return out.finish();
}

// The list of uncertain components is data, not part of the program text.
// Decode explicit low/high words to avoid backend-dependent index storage.
KernelCode gather_terms(ApiKind api, const ReductionPlan& plan, const View& src, std::size_t count) {
    Kernel out(api, src.dtype());
    out << "#define N " << out.param(plan.length()) << "\n#define C " << (complex_type(src.dtype()) ? 2 : 1)
        << "\n";
    out.begin();
    out.arg("const real* x");
    out.arg("const unsigned* ids");
    out.arg("real* terms");
    out.body(count);
    out << "idx_t j=i/N,k=i%N,r=((idx_t)ids[2*j+1]<<32)|ids[2*j];\n"
        << "idx_t row=r/C, pos=" << out.param(src.origin()) << "+" << out.index(plan.outer(), "row") << "+"
        << out.index(plan.inner(), "k") << ";\n"
        << "terms[i]=x[pos*C+r%C];}";
    return out.finish();
}

namespace {
const char* component_type(DType type) {
    if (type == DType::boolean) return "unsigned char";
    if (type == DType::int32) return "int";
    return wide_type(type) ? "double" : "float";
}
} // namespace

KernelCode cast(ApiKind api, const View& src, DType to) {
    const auto from = src.dtype();
    Kernel out(api, to, wide_type(from));
    out.begin();
    out.arg(std::string("const ") + component_type(from) + "* x");
    out.arg(std::string(component_type(to)) + "* y");
    out.body(element_count(src.shape()));
    out << "idx_t j=" << address(out, src) << ";";
    const auto x = complex_type(from) ? "x[2*j]" : "x[j]";
    if (to == DType::boolean) {
        out << "y[i]=(" << x << "!=0" << (complex_type(from) ? " || x[2*j+1]!=0" : "") << ");";
    } else if (complex_type(to)) {
        out << "y[2*i]=" << x << ";y[2*i+1]=" << (complex_type(from) ? "x[2*j+1]" : "0") << ";";
    } else if (to == DType::int32) {
        // Exponent outputs are always in range. Make accidental invalid
        // conversions deterministic as well.
        out << "y[i]=(" << x << ">=-2147483648.0f && " << x << "<2147483648.0f)?(int)" << x
            << ":(-2147483647-1);";
    } else
        out << "y[i]=" << x << ";";
    out << "}";
    return out.finish();
}

KernelCode copy(ApiKind api, DType type, const Layout& from, std::size_t start, const Layout& to,
                std::size_t origin) {
    Kernel out(api, type);
    out.begin();
    // Copy storage bits, including signed zeros, subnormals and NaN payloads.
    // Address arithmetic and the physical word size are independent. In
    // particular OpenCL does not promise that long long is a 64-bit word.
    const unsigned words = type == DType::boolean ? 1u : static_cast<unsigned>(width(type) / 4);
    const auto word = type == DType::boolean ? "unsigned char" : "unsigned";
    out.arg(std::string("const ") + word + "* x");
    out.arg(std::string(word) + "* y");
    out.body(element_count(from.shape));
    out << "idx_t src=(" << out.param(start) << "+" << out.index(from, "i") << ")*" << words << ",dst=("
        << out.param(origin) << "+" << out.index(to, "i") << ")*" << words << ";\n"
        << "y[dst]=x[src];";
    for (unsigned j = 1; j < words; ++j) out << "y[dst+" << j << "]=x[src+" << j << "];";
    out << "}";
    return out.finish();
}

} // namespace radix::gpu::source
