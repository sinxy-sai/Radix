#pragma once
#include "driver.hpp"
#include <ostream>

namespace radix::gpu::source {

// Language-specific syntax and numerical substitutions. These emitters
// have no SDK dependencies and can all be exercised on CPU-only hosts.
struct Dialect {
    void (*preamble)(std::ostream&, bool fp64);
    const char* entry;
    const char* space;
    const char* previous32;
    const char* previous64;
    const char* index = "){idx_t i=(idx_t)GROUP*128+LANE;\n";
    const char* group = "";
    const char* index_type = "unsigned long long";
    const char* counter = "unsigned";
    const char* math = "";
    const char* arithmetic = "";
    const char* product_guard = nullptr;
    bool buffer_attributes = false;
    bool (*special)(std::ostream&, tensor::Operation, const std::string&, const std::string&,
                    const std::string&) = nullptr;
    // Optional device-specific scaled norm using arithmetic and partial_t.
    const char* norm_body = nullptr;
};
const Dialect& cuda();
const Dialect& hip();
const Dialect& opencl();
const Dialect& metal();
inline const Dialect& dialect(ApiKind api) {
    switch (api) {
        case ApiKind::cuda: return cuda();
        case ApiKind::hip: return hip();
        case ApiKind::opencl: return opencl();
        case ApiKind::metal: return metal();
    }
    throw std::invalid_argument("unknown GPU dialect");
}

}  // namespace radix::gpu::source
