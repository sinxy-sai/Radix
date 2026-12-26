#pragma once

// MSVC otherwise emits out-of-line calls and spills the high/low pairs
// between individual polynomial steps in Release builds.
#if defined(_MSC_VER) && defined(NDEBUG)
#define RADIX_KERNEL_INLINE __forceinline
#else
#define RADIX_KERNEL_INLINE inline
#endif

// Keep long, rarely taken refinements out of the hot call frame.
#if defined(_MSC_VER)
#define RADIX_COLD __declspec(noinline)
#elif defined(__GNUC__)
#define RADIX_COLD __attribute__((noinline, cold))
#else
#define RADIX_COLD
#endif
