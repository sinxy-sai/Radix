#pragma once

#include <radix/elementary/dispatch.hpp>
#include "scalar_exp.hpp"
#include "scalar_log.hpp"
#include "scalar_trig.hpp"

namespace radix::elementary::detail {

template<class Ops>
constexpr Functions kernels() noexcept {
    using backend::Op;
    return {circular<Op::sin, Ops>, circular<Op::cos, Ops>, circular<Op::tan, Ops>,
            inverse<Ops, false>, inverse<Ops, true>, arctangent<Ops>, angle<Ops>,
            exponential<Op::exp, Ops>, exponential<Op::exp2, Ops>, exponential<Op::expm1, Ops>,
            logarithm<Op::log, Ops>, log_shifted<Ops>, logarithm<Op::log2, Ops>,
            logarithm<Op::log10, Ops>, power<Ops>};
}

}  // namespace radix::elementary::detail
