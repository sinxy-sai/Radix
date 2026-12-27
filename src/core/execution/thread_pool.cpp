#include "context.hpp"

#include <array>
#include <atomic>
#include <cfenv>
#include <condition_variable>
#include <exception>
#include <memory>
#include <mutex>
#include <new>
#include <system_error>
#include <thread>
#ifndef _WIN32
#include <unistd.h>
#endif
#if defined(__i386__) || defined(__x86_64__) || defined(_M_X64) || defined(_M_IX86)
#include <immintrin.h>
#endif

namespace radix::execution {

namespace detail {
namespace {

struct Job {
    const std::size_t count;
    const void* context;
    Task task;
    std::atomic<std::size_t>& next;
    const Context caller = current_context();
    // A persistent thread must not inherit the controls of the first caller.
    std::fenv_t environment{};
    const bool captured = std::fegetenv(&environment) == 0;
    std::atomic<bool> failed{};
    std::exception_ptr error{};

    void work() noexcept {
        // Workers are reused across unrelated calls. Install the calling
        // thread's SIMD and scheduling limits once for the whole job.
        ScopedContext scope(caller);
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

// The caller owns the Job until every accepted ticket has finished. A
// delayed worker may still be asleep after all task indices were consumed.
// Cancel its unclaimed ticket without waiting for an OS wake-up.
enum class Status : unsigned { idle, parked, posted, running, joining, stop };

// Brief polling amortizes consecutive batches without keeping idle CPUs busy.
constexpr int spin_limit = 1536;

inline void relax() noexcept {
#if defined(__i386__) || defined(__x86_64__) || defined(_M_X64) || defined(_M_IX86)
    _mm_pause();
#elif defined(__aarch64__) && (defined(__clang__) || defined(__GNUC__))
    __asm__ __volatile__("yield");
#else
    std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4324) // Isolate each worker's state on its own cache line.
#endif
struct alignas(64) Worker {
    std::atomic<Status> state{Status::idle};
    Job* request{};
    std::thread thread;
    // Own the waiting primitives. MinGW's shared atomic-wait table can
    // have been destroyed by the time a process-level team is joined.
    std::mutex mutex;
    std::condition_variable changed;

    void wait(Status expected) noexcept {
        std::unique_lock lock(mutex);
        changed.wait(lock, [&] { return state.load(std::memory_order_acquire) != expected; });
    }

    void wake() noexcept {
        // The state transition is already published. Taking the lock here
        // closes the race between checking the predicate and sleeping.
        std::lock_guard lock(mutex);
        changed.notify_one();
    }

    void signal(Status next) noexcept {
        if (state.exchange(next, std::memory_order_release) == Status::parked) wake();
    }

    void loop() noexcept {
        for (;;) {
            auto s = state.load(std::memory_order_relaxed);
            for (int i = 0; s == Status::idle && i < spin_limit; ++i) {
                relax();
                s = state.load(std::memory_order_relaxed);
            }
            if (s == Status::stop) return;
            if (s == Status::idle) {
                if (state.compare_exchange_strong(s, Status::parked, std::memory_order_relaxed))
                    wait(Status::parked);
                continue;
            }
            // Only a successful claim may read request. A cancellation
            // followed by another post thus picks up the new descriptor.
            if (s == Status::posted &&
                state.compare_exchange_strong(s, Status::running, std::memory_order_acquire)) {
                if (request->captured) std::fesetenv(&request->environment);
                request->work();
                if (state.exchange(Status::idle, std::memory_order_release) == Status::joining) wake();
            }
        }
    }

    void finish() noexcept {
        auto s = state.load(std::memory_order_acquire);
        if (s == Status::posted && state.compare_exchange_strong(s, Status::idle, std::memory_order_acq_rel))
            return;
        for (int i = 0; s == Status::running && i < spin_limit; ++i) {
            relax();
            s = state.load(std::memory_order_acquire);
        }
        if (s == Status::running &&
            state.compare_exchange_strong(s, Status::joining, std::memory_order_acq_rel))
            wait(Status::joining);
    }
};

#ifdef _MSC_VER
#pragma warning(pop)
#endif

struct Workers {
    std::array<Worker, max_threads - 1> slots;
    std::size_t count{};

    void execute(Job& job, std::size_t requested) {
        requested = std::min(requested, slots.size());
        try {
            while (count < requested) {
                auto& w = slots[count];
                w.thread = std::thread([&w] { w.loop(); });
                ++count;
            }
        } catch (const std::system_error&) {
            // Continue with the threads already available.
        }
        const auto n = std::min(count, requested);
        for (std::size_t i = 0; i < n; ++i) {
            slots[i].request = &job;
            slots[i].signal(Status::posted);
        }
        job.work();
        for (std::size_t i = 0; i < n; ++i) slots[i].finish();
    }

    ~Workers() {
        for (std::size_t i = 0; i < count; ++i) slots[i].signal(Status::stop);
        for (std::size_t i = 0; i < count; ++i) slots[i].thread.join();
    }
};

constinit std::atomic_flag busy = ATOMIC_FLAG_INIT;
constinit std::atomic<bool> retiring{};

struct ProcessWorkers {
    std::unique_ptr<Workers> workers;
#ifndef _WIN32
    // A fork copies thread handles without the threads. Never join a
    // parent's handles or publish a child job to its parked workers.
    pid_t owner = getpid();
    void detach_parent() noexcept {
        if (owner != getpid()) {
            (void)workers.release();
            owner = getpid();
        }
    }
#endif
    ~ProcessWorkers() {
        retiring.store(true, std::memory_order_release);
#ifndef _WIN32
        detach_parent();
#endif
    }
    void execute(Job& job, std::size_t n) {
#ifndef _WIN32
        detach_parent();
#endif
        if (!workers) {
            try {
                workers = std::make_unique<Workers>();
            } catch (const std::system_error&) {
                job.work();
                return;
            } catch (const std::bad_alloc&) {
                job.work();
                return;
            }
        }
        workers->execute(job, n);
    }
};

ProcessWorkers& team() {
    static ProcessWorkers pool;
    return pool;
}
} // namespace

bool team_available() noexcept {
    return !busy.test(std::memory_order_relaxed);
}

#ifdef _WIN32
void stop_workers() noexcept {
    // Python runs its exit hooks before DLL teardown under the loader lock.
    retiring.store(true, std::memory_order_release);
    while (busy.test_and_set(std::memory_order_acquire)) std::this_thread::yield();
    team().workers.reset();
    busy.clear(std::memory_order_release);
}
#endif

void run_team(std::size_t tasks, std::size_t threads, const void* context, Task task) {
    // Concurrent and nested jobs run on their callers. No task depends
    // on an unclaimed ticket starting on another thread.
    if (retiring.load(std::memory_order_acquire) || busy.test_and_set(std::memory_order_acquire)) {
        for (std::size_t i = 0; i < tasks; ++i) task(context, i);
        return;
    }
    struct Release {
        ~Release() { busy.clear(std::memory_order_release); }
    } release;
    alignas(64) std::atomic<std::size_t> next{};
    alignas(64) Job job{tasks, context, task, next};
    if (retiring.load(std::memory_order_acquire))
        job.work();
    else
        team().execute(job, threads - 1);
    if (job.error) std::rethrow_exception(job.error);
}

} // namespace detail
} // namespace radix::execution
