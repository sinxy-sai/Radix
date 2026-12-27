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

    std::string index(const Layout& layout, std::string variable) {
        std::string expr = "((idx_t)0";
        std::size_t divisor = 1;
        for (auto i = layout.shape.size(); i--;) {
            // Each caller checks the flat range first. The leading
            // coordinate needs no remainder and the trailing no division.
            // Rank-one views reduce to a single signed-stride multiply.
            std::string coordinate = "(" + variable + ")";
            if (i + 1 < layout.shape.size()) coordinate = "(" + coordinate + "/" + param(divisor) + ")";
            if (i) coordinate = "(" + coordinate + "%" + param(layout.shape[i]) + ")";
            expr += "+" + coordinate + "*" + param(layout.strides[i]);
            divisor *= layout.shape[i];
        }
        return expr + ")";
    }
    Kernel(ApiKind api, DType type, bool wide = false) : lang(dialect(api)) {
        imbue(std::locale::classic());
        lang.preamble(*this, wide || wide_type(type));
        *this << "typedef " << (wide_type(type) ? "double" : "float") << " real;\n"
              << "typedef " << (wide ? "double" : "float") << " acc_t;\n"
              << "typedef " << lang.index_type << " idx_t;\n"
              << "#define RDX_PARAM(j) (((idx_t)rdx_meta[(j)+1]<<32)|(idx_t)rdx_meta[j])\n";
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
