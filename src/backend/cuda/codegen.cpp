#include "backend/dialect.hpp"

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
    static const Dialect value{preamble, "extern \"C\" __global__ ", "", "__uint_as_float(__float_as_uint(x)-1u)",
        "__longlong_as_double(__double_as_longlong(x)-1)"};
    return value;
}
}  // namespace radix::gpu::source
