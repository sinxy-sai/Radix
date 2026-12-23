#include <radix/elementary.hpp>

#include <array>
#include <barrier>
#include <cstddef>
#include <thread>

int main() {
    namespace el = radix::elementary;
    // Race the first call from unary and binary entry points. No calls
    // to backend detection or elementary functions before the barrier.
    std::array<std::thread, 8> workers;
    std::array<bool, 8> valid{};
    std::barrier start(static_cast<std::ptrdiff_t>(workers.size()));
    for (std::size_t i = 0; i < workers.size(); ++i) {
        workers[i] = std::thread([&, i] {
            start.arrive_and_wait();
            const double first = i % 2 == 0 ? el::exp2(3.) : el::pow(2., 3.);
            valid[i] = first == 8. && el::log2(8.) == 3. && el::cos(0.f) == 1.f
                       && el::atan2(0., 1.) == 0. && el::sin(0.5) == 0x1.eaee8744b05f0p-2;
        });
    }
    for (auto& worker : workers) worker.join();
    for (bool ok : valid) if (!ok) return 1;
    return 0;
}
