#pragma once
#include "driver.hpp"
#include <ostream>

namespace radix::gpu::source {

// Language-specific syntax and numerical substitutions. These emitters
// have no SDK dependencies and can all be exercised on CPU-only hosts.
struct WordCast {
    const char* bits;  // positive or signed real x -> word_t
    const char* value; // word_t u -> real
    const char* leading_zeros;
};

struct Dialect {
    void (*preamble)(std::ostream&, bool fp64);
    const char* entry;
    const char* space;
    WordCast binary32;
    WordCast binary64;
    const char* index = "){idx_t i=(idx_t)GROUP*128+LANE;\n";
    const char* group = "";
    const char* index_type = "unsigned long long";
    const char* counter = "unsigned";
    const char* math = "";
    const char* arithmetic = "";
    const char* product_guard = nullptr;
    bool buffer_attributes = false;
    // The same lookup drives both capability reports and code generation.
    // Querying support never needs to construct a dummy source stream.
    using Replacement = void (*)(std::ostream&, tensor::Operation, std::string_view, std::string_view,
                                 std::string_view);
    Replacement (*replacement)(tensor::Operation) = [](tensor::Operation) -> Replacement { return nullptr; };
    // Optional device-specific scaled norm using arithmetic and partial_t.
    const char* norm_body = nullptr;
};
const Dialect& cuda();
const Dialect& hip();
const Dialect& opencl();
const Dialect& metal();
inline const Dialect& dialect(ApiKind api) {
    switch (api) {
        case ApiKind::cuda:
            return cuda();
        case ApiKind::hip:
            return hip();
        case ApiKind::opencl:
            return opencl();
        case ApiKind::metal:
            return metal();
    }
    throw std::invalid_argument("unknown GPU dialect");
}

} // namespace radix::gpu::source
