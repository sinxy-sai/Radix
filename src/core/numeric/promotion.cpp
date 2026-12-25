#include <radix/core/precision.hpp>

namespace radix {

DType promote(std::span<const DType> inputs) {
    if (inputs.empty()) throw ShapeError("at least one input type is required");
    DType result = DType::float32;
    for (auto type : inputs) result = computation_type(result, type);
    return result;
}

bool can_cast(DType from, DType to) noexcept {
    if (from < DType::boolean || from > DType::complex128 || to < DType::boolean || to > DType::complex128) return false;
    if (from == to || from == DType::boolean) return true;
    if (to == DType::boolean || (from >= DType::complex64 && to < DType::complex64)) return false;
    const auto digits = [](DType t) {
        if (t <= DType::uint64) return (8 << ((static_cast<int>(t) - 1) / 2)) - (static_cast<int>(t) & 1);
        if (t == DType::float16) return 11;
        return t == DType::float32 || t == DType::complex64 ? 24 : 53;
    };
    if (to <= DType::uint64) {
        if (from > DType::uint64) return false;
        if ((static_cast<int>(from) & 1) && !(static_cast<int>(to) & 1)) return false;
    }
    return digits(from) <= digits(to);
}

}  // namespace radix
