#include "gpu/dialect.hpp"

namespace radix::gpu::source {
namespace {
void preamble(std::ostream& out, bool) {
    out << R"(
#define FN __device__ inline
#define SHARED __shared__
#define SYNC __syncthreads()
#define LANE threadIdx.x
#define GROUP blockIdx.x
#define TICKET(p) atomicAdd(p,1u)
)";
}
}  // namespace

const Dialect& cuda() {
    static const Dialect value{preamble, "extern \"C\" __global__ ", "",
        {"__float_as_uint(x)", "__uint_as_float(u)", "__clz(u)"},
        {"__double_as_longlong(x)", "__longlong_as_double(u)", "__clzll(u)"}};
    return value;
}
}  // namespace radix::gpu::source
