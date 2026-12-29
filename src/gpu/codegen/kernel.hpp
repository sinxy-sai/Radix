#pragma once

#include "gpu/dialect.hpp"
#include <sstream>

namespace radix::gpu::source {

struct Kernel : std::ostringstream {
    const Dialect& lang;
    unsigned params{};
    std::vector<std::uint32_t> words;

    // Use two explicitly sized words on all backends. Negative strides
    // wrap in unsigned index arithmetic after view bounds are checked.
    std::string param(std::uint64_t value) {
        const auto at = words.size();
        words.push_back(static_cast<std::uint32_t>(value));
        words.push_back(static_cast<std::uint32_t>(value >> 32));
        return "RDX_PARAM(" + std::to_string(at) + ")";
    }

    std::string quotient(const Layout& layout, const std::string& variable, std::uint64_t d) {
        constexpr auto unit = std::uint64_t{1} << 32;
        if (element_count(layout.shape) > unit) return "((idx_t)(" + variable + ")/" + param(d) + ")";
        // d is the size of a nontrivial suffix below another nontrivial
        // axis, so both d and floor(2^32/d) fit in one 32-bit word.
        const auto scale = unit / d;
        return "rdx_quotient((unsigned)(" + variable + ")," + param((scale << 32) | d) + ")";
    }

    std::string index(const Layout& layout, std::string variable) {
        // The offset is i*s_last plus one correction per axis boundary:
        // floor(i / suffix) * (s_prev - extent*s_next). All arithmetic
        // wraps modulo 2^64, including for broadcast and negative strides.
        // Never emit a divide between contiguous axes. Equally ranked
        // linear slices still share one kernel regardless of their step.
        std::string expr;
        std::uint64_t suffix = 1, span = 0;
        for (auto j = layout.shape.size(); j--;) {
            const auto extent = layout.shape[j];
            if (extent <= 1) continue;
            const auto stride = static_cast<std::uint64_t>(layout.strides[j]);
            if (suffix == 1)
                expr = "((idx_t)(" + variable + ")*" + param(stride);
            else if (stride != span)
                expr += "+" + quotient(layout, variable, suffix) + "*" + param(stride - span);
            span = stride * extent;
            suffix *= extent;
        }
        return expr.empty() ? "((idx_t)0)" : expr + ")";
    }
    Kernel(ApiKind api, DType type, bool wide = false) : lang(dialect(api)) {
        imbue(std::locale::classic());
        lang.preamble(*this, wide || wide_type(type));
        *this << "typedef " << (wide_type(type) ? "double" : "float") << " real;\n"
              << "typedef " << (wide ? "double" : "float") << " acc_t;\n"
              << "typedef " << lang.index_type << " idx_t;\n"
              << "#define RDX_PARAM(j) (((idx_t)rdx_meta[(j)+1]<<32)|(idx_t)rdx_meta[j])\n"
              << R"(
// For i < 2^32, i*floor(2^32/d)/2^32 is at most i/d and less than
// one below it. Its high word q is exact or one low. q*d fits in i.
FN idx_t rdx_quotient(unsigned i,idx_t plan){
    unsigned d=(unsigned)plan;
    unsigned q=(unsigned)(((idx_t)i*(unsigned)(plan>>32))>>32);
    return (idx_t)(q+(i-q*d>=d));
}
)";
    }

    void representation(bool wide) {
        const auto& cast = wide ? lang.binary64 : lang.binary32;
        if (!cast.bits) throw ShapeError("unsupported device precision");
        *this << "typedef " << (wide ? "idx_t" : "unsigned") << " word_t;\n"
              << "#define RDX_F " << (wide ? 52 : 23) << "\n"
              << "#define RDX_BIAS " << (wide ? 1023 : 127) << "\n"
              << "FN word_t rdx_bits(real x){return " << cast.bits << ";}\n"
              << "FN real rdx_value(word_t u){return " << cast.value << ";}\n"
              << "FN int rdx_clz(word_t u){return (int)" << cast.leading_zeros << ";}\n";
    }

    KernelCode finish() {
        auto src = str();
        // Match the literal width to idx_t. Both OpenCL C and Metal use
        // ulong for 64-bit indices, including wrapped negative strides.
        if (std::string_view(lang.index_type) == "ulong")
            for (auto i = src.find("ULL"); i != std::string::npos; i = src.find("ULL", i + 2))
                src.erase(i + 2, 1);
        return {std::move(src), std::move(words)};
    }

    void begin() {
        *this << lang.entry << "void run(";
        arg("const unsigned* rdx_meta");
    }

    void arg(const std::string& declaration) {
        if (params) *this << ',';
        *this << lang.space << declaration;
        if (lang.buffer_attributes) {
            if (params >= 31) throw ShapeError("Metal buffer limit exceeded");
            *this << " [[buffer(" << params << ")]]";
        }
        ++params;
    }

    void group_body() { *this << lang.group << "){\n"; }

    void body(std::size_t count) {
        if (lang.buffer_attributes && count > 0xffffffffULL) throw ShapeError("Metal grid limit exceeded");
        *this << lang.index;
        *this << "if(i>=" << param(count) << ") return;\n";
    }
};

inline constexpr auto pair_type = R"(
typedef struct { real x,y; } pair_t;
FN pair_t pair_make(real x,real y){pair_t z={x,y};return z;}
)";

inline std::string address(Kernel& out, const View& view) {
    auto start = out.param(view.origin());
    return start + "+" + out.index(view.layout(), "i");
}

} // namespace radix::gpu::source
