#include "gpu/dialect.hpp"

namespace radix::gpu::source {
namespace {
void preamble(std::ostream& out, bool fp64) {
    if (fp64) out << "#pragma OPENCL EXTENSION cl_khr_fp64 : enable\n";
    out << R"(
#pragma OPENCL FP_CONTRACT OFF
#define FN static inline
#define SHARED __local
#define SYNC barrier(CLK_LOCAL_MEM_FENCE)
#define LANE get_local_id(0)
#define GROUP get_group_id(0)
#define TICKET(p) atomic_inc(p)
)";
}
}  // namespace

const Dialect& opencl() {
    static const Dialect value{preamble, R"(__kernel )", "__global ",
        {"as_uint(x)", "as_float(u)", "clz(u)"},
        {"as_ulong(x)", "as_double(u)", "clz(u)"},
        "){idx_t i=get_global_id(0);\n", "", "ulong"};
    return value;
}
}  // namespace radix::gpu::source
