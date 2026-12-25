#include "context.hpp"

#include <charconv>
#include <cstdlib>
#include <string_view>
#include <thread>

namespace radix::execution {
constinit thread_local Context detail::active{};

Context current_context() noexcept { return detail::active; }
Context set_context(Context value) noexcept {
    auto old = detail::active;
    detail::active = value;
    return old;
}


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
    const auto requested = detail::active.threads;
    return requested ? std::min(limit, requested) : limit;
}

}  // namespace radix::execution
