#include <radix/core/workspace.hpp>

namespace radix::memory {

void Workspace::reserve(std::size_t bytes) {
    if (bytes <= bytes_) return;
    auto* next = resource_->allocate(checked_product(bytes, 1), alignment);
    release();
    ptr_ = next;
    bytes_ = bytes;
}

void Workspace::release() noexcept {
    if (ptr_) resource_->deallocate(ptr_, bytes_, alignment);
    ptr_ = nullptr;
    bytes_ = 0;
}

}  // namespace radix::memory
