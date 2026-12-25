#pragma once

#include <cstddef>
#include <memory_resource>

namespace radix::memory {

// Borrowed resources must outlive their arrays and workspaces. The default
// resource reuses the same aligned storage pool as Buffer.
[[nodiscard]] std::pmr::memory_resource& resource() noexcept;

// Only inactive storage is counted or released. Per-thread on native TLS
// platforms, shared small-block slots on MinGW.
[[nodiscard]] std::size_t cached_bytes() noexcept;
void clear_cache() noexcept;

}  // namespace radix::memory
