#pragma once

namespace radix::backend {

// Highest enabled array backend. Unsupported operations still run scalar code.
[[nodiscard]] const char* name() noexcept;

// Whether scalar and vector trigonometric and exponential kernels use FMA3.
[[nodiscard]] bool fma_enabled() noexcept;

}  // namespace radix::backend
