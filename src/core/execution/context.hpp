#pragma once

#include <radix/core/execution.hpp>

namespace radix::execution::detail {

extern constinit thread_local Context active;

}  // namespace radix::execution::detail
