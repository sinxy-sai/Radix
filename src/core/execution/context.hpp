#pragma once

#include <radix/core/execution.hpp>

namespace radix::execution::detail {

inline constexpr std::size_t max_threads = 32;
inline constinit thread_local Context active{};
bool team_available() noexcept;
#ifdef _WIN32
void stop_workers() noexcept;
#endif

} // namespace radix::execution::detail
