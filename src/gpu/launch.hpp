#pragma once

#include "driver.hpp"
#include <utility>

namespace radix::gpu::detail {

// A plan's shape, argument order, strides and origins are immutable.
// Keep only these values and the source. Operand and result pointers
// are supplied anew for every launch. The driver owns compiled modules.
struct PreparedLaunch {
private:
    std::once_flag ready_;
    std::string text_;
    Memory params_;
    std::once_flag refinement_ready_;
    std::unique_ptr<PreparedLaunch> refinement_;

    void initialize(Driver&, KernelCode);
    void invoke(Driver&, std::span<void* const>, std::size_t, unsigned) const;

public:
    // The refinement pass has a different signature. Its shape stays
    // constant, but the compacted cell IDs and their count are supplied
    // as fresh launch arguments. Most blocks never need this second pass.
    PreparedLaunch* refinement() {
        std::call_once(refinement_ready_, [&] { refinement_ = std::make_unique<PreparedLaunch>(); });
        return refinement_.get();
    }

    template <class Generate>
    void run(Driver& d, std::span<void* const> args, std::size_t count, unsigned block, Generate&& generate) {
        std::call_once(ready_, [&] { initialize(d, generate()); });
        invoke(d, args, count, block);
    }
};

} // namespace radix::gpu::detail

namespace radix::gpu {

// Unbound calls and data-dependent replay do not retain metadata. In
// particular a replay window can change on every execution of one plan.
template <class Generate>
void dispatch(Driver& d, detail::PreparedLaunch* prepared, std::span<void* const> args, std::size_t count,
              Generate&& generate, unsigned block = 0) {
    if (prepared)
        prepared->run(d, args, count, block, std::forward<Generate>(generate));
    else
        submit(d, generate(), args, count, block);
}

} // namespace radix::gpu
