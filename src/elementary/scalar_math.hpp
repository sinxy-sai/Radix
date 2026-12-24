#pragma once

#include <radix/detail/elementary_dispatch.hpp>
#include "scalar_exp.hpp"
#include "scalar_log.hpp"
#include "scalar_trig.hpp"

namespace radix::elementary::detail {

template<class Ops>
constexpr Functions kernels(
    Functions::Unary exp = exponential<backend::Op::exp, Ops>,
    Functions::Unary log = logarithm<backend::Op::log, Ops>,
    Functions::Unary log10 = logarithm<backend::Op::log10, Ops>) noexcept {
    using backend::Op;
    return {circular<Op::sin, Ops>, circular<Op::cos, Ops>, circular<Op::tan, Ops>,
            inverse<Ops, false>, inverse<Ops, true>, arctangent<Ops>, angle<Ops>,
            exp, exponential<Op::exp2, Ops>, exponential<Op::expm1, Ops>,
            log, log_shifted<Ops>, logarithm<Op::log2, Ops>, log10, power<Ops>};
}

}  // namespace radix::elementary::detail
