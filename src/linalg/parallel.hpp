#pragma once

#include <radix/linalg.hpp>
#include <algorithm>
#include <cstddef>

namespace radix::linalg::detail {

using Task = void (*)(const void*, std::size_t);
void run_team(std::size_t tasks, std::size_t threads, const void* context, Task task);

// The caller participates. Small jobs use neither synchronization nor workers.
template<class Fn>
void parallel_for(std::size_t tasks, std::size_t useful_threads, const Fn& fn) {
    if (tasks > 1 && useful_threads > 1) {
        const auto threads = std::min({tasks, useful_threads, thread_limit()});
        if (threads > 1) {
            run_team(tasks, threads, &fn, [](const void* p, std::size_t index) {
                (*static_cast<const Fn*>(p))(index);
            });
            return;
        }
    }
    for (std::size_t i = 0; i < tasks; ++i) fn(i);
}

}  // namespace radix::linalg::detail
