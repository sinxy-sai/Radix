#pragma once

#include <radix/core/backend.hpp>
#include <radix/detail/elementary_dispatch.hpp>

namespace radix::elementary::detail {

extern const Functions portable;
#ifdef RADIX_HAS_FMA
extern const Functions fused;
#endif

}  // namespace radix::elementary::detail
