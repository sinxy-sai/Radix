#pragma once

namespace radix::backend {

// Highest enabled array backend. Unsupported operations still run scalar code.
[[nodiscard]] const char* name() noexcept;

}  // namespace radix::backend
