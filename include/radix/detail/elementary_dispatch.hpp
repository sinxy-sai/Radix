#pragma once

#include <atomic>

namespace radix::elementary::detail {

struct Functions {
    using Unary = double (*)(double) noexcept;
    Unary sin, cos, tan, asin, acos, atan;
    double (*atan2)(double, double) noexcept;
    Unary exp, exp2, expm1;
    Unary log, log1p, log2, log10;
    double (*pow)(double, double) noexcept;
};

// Const-initialized so that the API also works during static initialization.
extern std::atomic<const Functions*> selected;

// Both tables are immutable and constant-initialized. The pointer only
// redirects calls, so it does not publish any dynamically built data.
inline const Functions& functions() noexcept {
    return *selected.load(std::memory_order_relaxed);
}

}  // namespace radix::elementary::detail
