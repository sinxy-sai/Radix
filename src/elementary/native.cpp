#ifdef RADIX_HAS_FMA
#include "backend/fma_ops.hpp"
#endif
#include "scalar_math.hpp"

namespace radix::elementary::detail {

#ifdef RADIX_HAS_FMA
using Ops = backend::math::Fused;
#else
using Ops = backend::math::Portable;
#endif

double native_exp(double x) noexcept { return exponential<backend::Op::exp, Ops>(x); }
double native_log(double x) noexcept { return logarithm<backend::Op::log, Ops>(x); }
double native_log10(double x) noexcept { return logarithm<backend::Op::log10, Ops>(x); }

// First calls through the table and subsequent direct calls use the
// same three entry points, even in a build without hardware FMA.
constinit const Functions native = kernels<Ops>(native_exp, native_log, native_log10);

}  // namespace radix::elementary::detail
