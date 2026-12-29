#pragma once

#include <radix/core/program.hpp>

namespace radix::gpu::source {

// Keep backend spellings private. Capability reporting and the actual
// call site use this same lookup; an empty name denotes an expression.
struct RealCall {
    std::string_view name;
    bool library{};
};

constexpr RealCall real_call(tensor::Operation op) {
    using enum tensor::Operation;
    using tensor::ResultRule;
    const auto& spec = tensor::info(op);
    if (op <= negate || op == conj || op == multiply_add || spec.domain == tensor::Domain::complex ||
        spec.rule == ResultRule::logical || spec.rule == ResultRule::predicate ||
        spec.rule == ResultRule::select)
        return {};
    switch (op) {
        case abs:
            return {"fabs"};
        case ieee_remainder:
            return {"remainder"};
        case sqrt:
        case trunc:
        case floor:
        case ceil:
        case round:
        case fmod:
        case copysign:
        case nextafter:
        case fma:
            return {spec.name};
        default:
            return {spec.name, true};
    }
}

} // namespace radix::gpu::source
