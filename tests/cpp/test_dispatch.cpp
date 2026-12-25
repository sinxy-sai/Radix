#include <radix/arithmetic.hpp>
#include <radix/elementary.hpp>
#include <radix/core/constants.hpp>

#include <array>
#include <atomic>
#include <barrier>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <thread>
#include <utility>

namespace {

std::atomic<unsigned> exits{0};

// Register this destructor before acquiring a spare in a new worker.
// Late allocations must work even if the spare has already been destroyed.
struct LateBuffer {
    ~LateBuffer() {
        // Keep the payload on the stack. MinGW may already have torn
        // down the storage for the thread_local object itself.
        radix::Buffer<double> keep(5);
        keep[4] = 42.;
        radix::Buffer<float> other(16);
        if (other[15] != 0.f || keep[4] != 42.) std::abort();
        exits.fetch_add(1, std::memory_order_relaxed);
    }
};

}  // namespace

int main() {
    namespace el = radix::elementary;
    // Race the first call from unary and binary entry points. No calls
    // to backend detection or elementary functions before the barrier.
    std::array<std::thread, 8> workers;
    std::array<bool, 8> valid{};
    std::array<radix::Buffer<double>, 8> transferred;
    std::barrier start(static_cast<std::ptrdiff_t>(workers.size()));
    for (std::size_t i = 0; i < workers.size(); ++i) {
        workers[i] = std::thread([&, i] {
            start.arrive_and_wait();
            bool first;
            switch (i % 6) {
                case 0: first = el::exp(1.) == 0x1.5bf0a8b145769p+1; break;
                case 1: first = el::log(2.) == 0x1.62e42fefa39efp-1; break;
                case 2: first = el::log10(1000.) == 3.; break;
                case 3: first = el::exp2(3.) == 8.; break;
                case 4: {
                    const float input[]{1.f, 2.f, -0.f};
                    const auto y = el::log<float>(input);
                    first = y[0] == 0.f && y[1] == 0x1.62e43p-1f && y[2] == -radix::constants::infinity<float>;
                    break;
                }
                default: first = el::pow(2., 3.) == 8.; break;
            }
            valid[i] = first && radix::arithmetic::round(-1.5f) == -2.f
                       && radix::arithmetic::floor(-1.25) == -2. && radix::arithmetic::fmod(-5., 2.) == -1.
                       && el::log2(8.) == 3. && el::cos(0.f) == 1.f
                       && el::atan2(0., 1.) == 0. && el::sin(0.5) == 0x1.eaee8744b05f0p-2;
            thread_local LateBuffer late;
            (void)late;
            radix::Buffer<double> x(5);
            x[4] = static_cast<double>(i);
            transferred[i] = std::move(x);
            // Keep a batch of live results separate from the blocks being reused.
            std::array<radix::Buffer<double>, 32> live;
            for (std::size_t j = 0; j < live.size(); ++j) {
                live[j] = radix::Buffer<double>(5);
                live[j][4] = static_cast<double>(i * live.size() + j);
            }
            for (unsigned j = 0; j < 256; ++j) {
                radix::Buffer<double> a(5);
                if (a[4] != 0.) valid[i] = false;
                a[4] = static_cast<double>(i + j + 1);
                radix::Buffer<float> b(16);
                if (b[15] != 0.f || a[4] != static_cast<double>(i + j + 1)) valid[i] = false;
                b[15] = -1.f;
            }
            for (std::size_t j = 0; j < live.size(); ++j) {
                if (live[j][4] != static_cast<double>(i * live.size() + j)) valid[i] = false;
            }
        });
    }
    for (auto& worker : workers) worker.join();
    if (exits.load(std::memory_order_relaxed) != workers.size()) return 1;
    for (bool ok : valid) if (!ok) return 1;
    for (std::size_t i = 0; i < transferred.size(); ++i) {
        if (transferred[i][4] != static_cast<double>(i)) return 1;
        transferred[i] = {};
    }
    // This worker's first memory operation is a release, with no earlier
    // allocation on this thread to initialize a cleanup handler.
    std::thread receiver([x = radix::Buffer<double>(5)]() mutable {
        thread_local LateBuffer late;
        (void)late;
        x[4] = 7.;
        [[maybe_unused]] const void* p = x.data();
        x = {};
        radix::Buffer<float> y(2);
        if (y[1] != 0.f) std::abort();
#if !defined(__MINGW32__)
        if (y.data() != p) std::abort();
#endif
    });
    receiver.join();
    if (exits.load(std::memory_order_relaxed) != workers.size() + 1) return 1;
    // After resolution the inline path must agree with the table,
    // including the high-word range check, infinities and signed zero.
    const auto& table = el::detail::functions();
    const auto bits = [](double x) { return std::bit_cast<std::uint64_t>(x); };
    for (double x : {-701., -700., -0., 0., 0x1.fffffffffffffp-1, 1., 1.00390625,
                     2., 699.9999999999999, 700., 701., 0x1.fffffffffffffp+1023}) {
        if (bits(el::exp(x)) != bits(table.exp(x))) return 1;
        if (x >= 0 && (bits(el::log(x)) != bits(table.log(x)) ||
                      bits(el::log10(x)) != bits(table.log10(x)))) return 1;
    }
    return 0;
}
