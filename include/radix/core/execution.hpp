#pragma once

#include <algorithm>
#include <cstddef>

namespace radix::execution {

// Maximum participants including the caller. RADIX_NUM_THREADS sets the
// process default. A scoped execution policy may lower the current limit.
[[nodiscard]] std::size_t thread_limit() noexcept;

enum class Simd { automatic, avx2, scalar };

enum class Work { streaming, arithmetic, reduction };
struct Schedule {
    std::size_t workers, grain, tile;
};

struct Context {
    std::size_t threads = 0; // zero uses the process limit
    std::size_t grain = 0; // zero selects the hardware policy
    Simd simd = Simd::automatic;
    int device = -1; // host, or an explicitly selected GPU registry index
    [[nodiscard]] Schedule schedule(std::size_t elements, std::size_t tasks, std::size_t bytes_per_element,
                                    Work work = Work::streaming) const noexcept;
    [[nodiscard]] std::size_t participants(std::size_t elements, std::size_t tasks) const noexcept;
};

// Per-caller settings for elementwise arrays. CPU and OS checks always
// take precedence over a requested maximum SIMD width.
[[nodiscard]] Context current_context() noexcept;
Context set_context(Context value) noexcept;

class ScopedContext {
public:
    explicit ScopedContext(Context value) noexcept : previous_(set_context(value)) {}
    ScopedContext(const ScopedContext&) = delete;
    ScopedContext& operator=(const ScopedContext&) = delete;
    ~ScopedContext() { set_context(previous_); }
private:
    Context previous_;
};

namespace detail {

using Task = void (*)(const void*, std::size_t);
void run_team(std::size_t tasks, std::size_t threads, const void* context, Task task);

}  // namespace detail

// The caller participates. Small jobs use neither synchronization nor workers.
template<class Fn>
void parallel_for(std::size_t tasks, std::size_t useful_threads, const Fn& fn) {
    if (tasks > 1 && useful_threads > 1) {
        const auto threads = std::min({tasks, useful_threads, thread_limit()});
        if (threads > 1) {
            detail::run_team(tasks, threads, &fn, [](const void* p, std::size_t index) {
                (*static_cast<const Fn*>(p))(index);
            });
            return;
        }
    }
    for (std::size_t i = 0; i < tasks; ++i) fn(i);
}

}  // namespace radix::execution
