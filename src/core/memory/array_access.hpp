#pragma once

#include <radix/core/array.hpp>

namespace radix::memory::detail {

// Only use when the kernel assigns every logical element before publication.
struct ArrayAccess {
    template <Storage T> static Array<T> output(Shape shape) {
        return Array<T>(typename Array<T>::ForOverwrite{}, std::move(shape));
    }
};

} // namespace radix::memory::detail
