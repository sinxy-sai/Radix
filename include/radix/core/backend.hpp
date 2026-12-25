#pragma once

#include <cstddef>
#include <string_view>

namespace radix::backend {

enum class Op { none, abs, trunc, floor, ceil, round, add, subtract, multiply, divide, fmod,
                sqrt, exp, exp2, expm1, log, log2, log10, log1p, pow,
                sin, cos, tan, asin, acos, atan, atan2, multiply_add, count };

enum class Kernel { scalar, avx2, avx2_fma, short_fma, avx512 };

// Query the planned contiguous, disjoint array path. Exceptional lanes and
// incomplete vector groups can still use the scalar implementation.
[[nodiscard]] Kernel select(Op op, unsigned bits, std::size_t n, bool broadcast = false) noexcept;
[[nodiscard]] Op operation(std::string_view name) noexcept;
[[nodiscard]] const char* kernel_name(Kernel kernel) noexcept;
[[nodiscard]] const char* cpu_profile() noexcept;

inline constexpr std::size_t short_limit = 32;

// Highest enabled array backend. Unsupported operations still run scalar code.
[[nodiscard]] const char* name() noexcept;

// Whether scalar and vector elementary kernels use FMA3.
[[nodiscard]] bool fma_enabled() noexcept;

}  // namespace radix::backend
