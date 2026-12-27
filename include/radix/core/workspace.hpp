#pragma once

#include <radix/core/allocator.hpp>
#include <radix/core/memory.hpp>
#include <radix/core/types.hpp>
#include <memory>

namespace radix::memory {

// Scratch storage for one worker. Calling get again invalidates prior spans.
class Workspace {
public:
    explicit Workspace(std::pmr::memory_resource& upstream = resource()) noexcept : resource_(&upstream) {}
    Workspace(const Workspace&) = delete;
    Workspace& operator=(const Workspace&) = delete;
    ~Workspace() { release(); }

    void reserve(std::size_t bytes);
    void release() noexcept;
    [[nodiscard]] std::size_t capacity() const noexcept { return bytes_; }

    template<Scalar T>
    [[nodiscard]] std::span<T> get(std::size_t count) {
        reserve(checked_product(count, sizeof(T)));
        auto* data = static_cast<T*>(ptr_);
        if (count) std::uninitialized_default_construct_n(data, count);
        return {data, count};
    }

private:
    std::pmr::memory_resource* resource_;
    void* ptr_{};
    std::size_t bytes_{};
};

}  // namespace radix::memory
