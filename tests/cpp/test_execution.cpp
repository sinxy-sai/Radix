#include "check.hpp"
#include <radix/core/execution.hpp>
#include <array>
#include <atomic>
#include <cfenv>
#include <chrono>
#include <cstdlib>
#include <stdexcept>
#include <thread>
#include <vector>

using namespace radix::execution;

namespace {
void check_rounding() {
#if defined(FE_TONEAREST) && defined(FE_DOWNWARD) && defined(FE_UPWARD)
    const int saved = std::fegetround();
    if (saved < 0) return;
    for (auto mode : {FE_TONEAREST, FE_DOWNWARD, FE_UPWARD, FE_TONEAREST}) {
        if (std::fesetround(mode)) continue;
        parallel_for(96, 8, [mode](std::size_t k) {
            if (k < 8) std::this_thread::sleep_for(std::chrono::microseconds(100));
            if (std::fegetround() != mode) throw std::runtime_error("stale worker rounding mode");
        });
        check(std::fegetround() == mode, "changed caller rounding mode");
    }
    check(!std::fesetround(saved), "failed to restore caller rounding mode");
#endif
}

void exercise(unsigned seed, unsigned rounds) {
    const auto outer = current_context();
    std::array<std::atomic<unsigned>, 193> counts{};
    for (unsigned i = 0; i < rounds; ++i) {
        const auto size = 2 + ((i * 47 + seed) % 191);
        const auto cap = 2 + ((i + seed) % 7);
        const auto mode = (i % 2) ? Simd::scalar : Simd::automatic;
        const auto tag = static_cast<int>(i + seed);
        ScopedContext scope({cap, size, mode, tag});
        parallel_for(size, cap, [&](std::size_t j) {
            const auto ctx = current_context();
            if (ctx.threads != cap || ctx.grain != size || ctx.simd != mode || ctx.device != tag)
                throw std::runtime_error("wrong execution context");
            if (j == size / 2 && i % 11 == 0) {
                ScopedContext inner({1, 1, Simd::scalar});
                parallel_for(9, 4, [&](auto) { counts[j].fetch_add(1, std::memory_order_relaxed); });
            } else
                counts[j].fetch_add(1, std::memory_order_relaxed);
        });
        for (unsigned j = 0; j < size; ++j)
            check(counts[j].exchange(0) == (j == size / 2 && i % 11 == 0 ? 9u : 1u),
                  "a task was lost or repeated");
        if (i % 37 == 0) {
            expect_error<std::runtime_error>(
                [&] {
                    parallel_for(97, cap, [](std::size_t j) {
                        if (j % 11 == 3) throw std::runtime_error("cancel a batch");
                    });
                },
                "lost parallel exception");
        }
        if (i % 107 == 0) std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
    check(current_context().device == outer.device, "did not restore outer execution context");
}
} // namespace

int main() {
    // Registered before the lazy team, so this also exercises late
    // users of the library after its worker threads have been joined.
    check(std::atexit([] {
              std::atomic<unsigned> count{};
              parallel_for(11, 4, [&](std::size_t) { ++count; });
              if (count.load() != 11) std::abort();
          }) == 0,
          "could not install exit check");
    check_rounding();
    exercise(0, 1200);
    std::vector<std::thread> threads;
    for (unsigned i = 1; i <= 5; ++i) threads.emplace_back([i] { exercise(10000 * i, 240); });
    for (auto& t : threads) t.join();
    exercise(2000, 300);
}
