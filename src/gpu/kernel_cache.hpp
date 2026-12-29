#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>

namespace radix::gpu {

// A plan retains the immutable source, never the driver handle. The
// position is only a hint. The slot may have been reused since launch.
struct KernelKey {
    std::shared_ptr<const std::string> text;
    std::size_t slot{};
    KernelKey() = default;
    explicit KernelKey(std::string s) : text(std::make_shared<const std::string>(std::move(s))) {}
};

// One cache per device, accessed under the driver's queue mutex. A
// prepared launch normally compares just one pointer. Different plans
// with identical source share the same allocation after the first hit.
template <class Handle, std::size_t Capacity = 64> class KernelCache {
    static_assert(Capacity > 0);
    struct Entry {
        KernelKey key;
        Handle value{};
        std::uint64_t used{};
    };
    std::array<Entry, Capacity> entries_{};
    std::size_t size_{};
    std::uint64_t clock_{};

public:
    Handle* find(KernelKey& key) noexcept {
        if (key.slot < size_) {
            auto& e = entries_[key.slot];
            if (e.key.text == key.text) {
                e.used = ++clock_;
                return &e.value;
            }
        }
        for (std::size_t i = 0; i < size_; ++i) {
            auto& e = entries_[i];
            if (*e.key.text != *key.text) continue;
            key = e.key;
            e.used = ++clock_;
            return &e.value;
        }
        return nullptr;
    }

    // Build first. A failed compilation or synchronization must not
    // discard a usable entry. Only the driver knows how to retire it.
    template <class Retire> Handle& insert(KernelKey& key, Handle value, Retire retire) {
        auto slot = size_;
        if (size_ == Capacity) {
            slot = 0;
            for (std::size_t i = 1; i < size_; ++i)
                if (entries_[i].used < entries_[slot].used) slot = i;
            retire(entries_[slot].value);
        } else
            ++size_;
        key.slot = slot;
        auto& e = entries_[slot];
        e = {key, std::move(value), ++clock_};
        return e.value;
    }

    template <class Retire> void clear(Retire retire) {
        while (size_) {
            auto& e = entries_[--size_];
            retire(e.value);
            e = {};
        }
    }
};
} // namespace radix::gpu
