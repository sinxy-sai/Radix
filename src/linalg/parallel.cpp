#include "parallel.hpp"

#include <atomic>
#include <charconv>
#include <cstdlib>
#include <exception>
#include <string_view>
#include <thread>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <vector>
#endif

namespace radix::linalg {

std::size_t thread_limit() noexcept {
    static const std::size_t limit = [] {
        constexpr std::size_t cap = 32;
        if (const char* raw = std::getenv("RADIX_NUM_THREADS")) {
            std::string_view text(raw);
            std::size_t n{};
            const auto end = text.data() + text.size();
            const auto parsed = std::from_chars(text.data(), end, n);
            if (parsed.ec == std::errc{} && parsed.ptr == end && n) return std::min(n, cap);
        }
        return std::clamp<std::size_t>(std::thread::hardware_concurrency(), 1, 8);
    }();
    return limit;
}

namespace detail {
namespace {

struct Job {
    const std::size_t count;
    const void* context;
    Task task;
    std::atomic<std::size_t>& next;
    std::atomic<bool> failed{};
    std::exception_ptr error{};

    void work() noexcept {
        try {
            while (!failed.load(std::memory_order_relaxed)) {
                const auto i = next.fetch_add(1, std::memory_order_relaxed);
                if (i >= count) break;
                task(context, i);
            }
        } catch (...) {
            if (!failed.exchange(true)) error = std::current_exception();
        }
    }
};

#ifdef _WIN32
// One reusable OS work item. The busy flag serializes publication and
// callbacks are always joined before the stack-based Job goes out of scope.
struct WorkItem {
    std::atomic<Job*> active{};
    PTP_WORK handle = CreateThreadpoolWork(worker, this, nullptr);

    static void CALLBACK worker(PTP_CALLBACK_INSTANCE, void* context, PTP_WORK) noexcept {
        static_cast<WorkItem*>(context)->active.load(std::memory_order_acquire)->work();
    }

    ~WorkItem() {
        if (handle) CloseThreadpoolWork(handle);
    }
};
#endif

}  // namespace

void run_team(std::size_t tasks, std::size_t threads, const void* context, Task task) {
    // Concurrent callers can still run serially, without starting nested teams.
    static std::atomic_flag busy = ATOMIC_FLAG_INIT;
    if (busy.test_and_set(std::memory_order_acquire)) {
        for (std::size_t i = 0; i < tasks; ++i) task(context, i);
        return;
    }
    struct Release {
        ~Release() { busy.clear(std::memory_order_release); }
    } release;
    // Keep the ticket counter off the read-mostly descriptor's cache line.
    alignas(64) std::atomic<std::size_t> next{};
    alignas(64) Job job{tasks, context, task, next};
#ifdef _WIN32
    static WorkItem pool;
    if (pool.handle) {
        pool.active.store(&job, std::memory_order_release);
        for (std::size_t i = 1; i < threads; ++i) SubmitThreadpoolWork(pool.handle);
    }
    job.work();
    if (pool.handle) {
        WaitForThreadpoolWorkCallbacks(pool.handle, TRUE);
        pool.active.store(nullptr, std::memory_order_relaxed);
    }
#else
    {
        std::vector<std::jthread> workers;
        try {
            workers.reserve(threads - 1);
            for (std::size_t i = 1; i < threads; ++i)
                workers.emplace_back([&] { job.work(); });
        } catch (const std::system_error&) {
            // Finish with the threads already created.
        }
        job.work();
    }
#endif
    if (job.error) std::rethrow_exception(job.error);
}

}  // namespace detail
}  // namespace radix::linalg
