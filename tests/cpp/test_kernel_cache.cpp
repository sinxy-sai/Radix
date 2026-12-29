#include "gpu/kernel_cache.hpp"
#include "check.hpp"

#include <array>
#include <stdexcept>

int main() {
    using radix::gpu::KernelCache;
    using radix::gpu::KernelKey;
    KernelCache<int, 2> cache;
    std::array<int, 5> released{};
    auto retire = [&](int handle) { ++released.at(handle); };
    auto lookup = [&](KernelKey& key) {
        auto* handle = cache.find(key);
        return handle ? *handle : 0;
    };
    KernelKey a("kernel-a"), b("kernel-b"), c("kernel-c"), other("kernel-a");
    check(!cache.find(a), "first launch must miss");
    cache.insert(a, 1, retire);
    cache.insert(b, 2, retire);
    check(a.text != other.text && lookup(other) == 1, "source equality across plans");
    check(a.text == other.text, "equivalent plans should share immutable source");
    check(!cache.find(c), "a different kernel of equal length must miss");

    // Simulate a CUDA or HIP error before a module can be unloaded.
    expect_error<std::runtime_error>(
        [&] { cache.insert(c, 3, [](int) { throw std::runtime_error("sync"); }); },
        "synchronization error was lost");
    check(!cache.find(c) && lookup(b) == 2 && lookup(a) == 1, "failed insert changed cache");

    cache.insert(c, 3, retire);
    check(released[2] == 1 && released[1] == 0, "least recently launched module must retire");
    check(!cache.find(b) && lookup(c) == 3, "a displaced plan cannot use a replacement module");
    cache.insert(b, 4, retire);
    check(!cache.find(other) && !cache.find(a) && lookup(b) == 4, "all aliases must rebind");
    cache.clear(retire);
    check(!cache.find(c) && !cache.find(b), "cleared cache must miss");
    for (int i = 1; i <= 4; ++i) check(released[i] == 1, "each module must be released exactly once");
    return 0;
}
