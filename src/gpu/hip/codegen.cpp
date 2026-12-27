#include "gpu/dialect.hpp"

namespace radix::gpu::source {
namespace {
void preamble(std::ostream& out, bool) {
    out << R"(
#define FN __attribute__((device)) inline
#define SHARED __attribute__((shared))
#define SYNC __builtin_amdgcn_s_barrier()
#define LANE __builtin_amdgcn_workitem_id_x()
#define GROUP __builtin_amdgcn_workgroup_id_x()
#define TICKET(p) __atomic_fetch_add(p,1u,__ATOMIC_RELAXED)
#define isfinite __builtin_isfinite
#define isnan __builtin_isnan
#define isinf __builtin_isinf
)";
    // Driver COMGR supplies OCML. No HIP SDK headers are needed.
    for (auto name : {"sqrt","sin","cos","exp","log","cosh","sinh","fabs","exp2","log2",
                      "expm1","log1p","log10","tan","asin","acos","atan","hypot","atan2",
                      "copysign","pow","fma","trunc","floor","ceil","round","fmod","cbrt",
                      "nextafter","remainder","tanh","asinh","acosh","atanh"}) {
        const auto op = std::string_view(name);
        const bool multi_arg = op=="hypot" || op=="atan2" || op=="pow" || op=="copysign" || op=="fma" ||
                               op=="fmod" || op=="nextafter" || op=="remainder";
        for (bool fp64 : {false,true}) {
            auto t = fp64 ? "double" : "float";
            auto args = std::string(t)+" a";
            if (multi_arg) args += std::string(",")+t+" b";
            if (op=="fma") args += std::string(",")+t+" c";
            auto symbol = "__ocml_"+std::string(name)+(fp64 ? "_f64" : "_f32");
            out << "extern \"C\" __attribute__((device)) " << t << ' ' << symbol << '(' << args << ");\n"
                  << "FN " << t << ' ' << name << '(' << args << "){return " << symbol
                  << "(a" << (multi_arg ? ",b" : "") << (op=="fma" ? ",c" : "") << ");}\n";
        }
    }
}
}  // namespace

const Dialect& hip() {
    static const Dialect value{preamble, "extern \"C\" __attribute__((global)) ", "",
        {"__builtin_bit_cast(word_t,x)", "__builtin_bit_cast(real,u)", "__builtin_clz(u)"},
        {"__builtin_bit_cast(word_t,x)", "__builtin_bit_cast(real,u)", "__builtin_clzll(u)"}};
    return value;
}
}  // namespace radix::gpu::source
