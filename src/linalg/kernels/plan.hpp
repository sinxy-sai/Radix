#pragma once

#include "gemm.hpp"
#include <algorithm>
#include <concepts>

namespace radix::linalg::detail::simd {

constexpr std::size_t round_up(std::size_t n, std::size_t multiple) noexcept {
    return (n + multiple - 1) / multiple * multiple;
}

inline constexpr std::size_t max_packed_depth = 16384;
inline constexpr std::size_t packing_capacity = 3 * 1024 * 1024;

struct PackingPlan { std::size_t stride, rows, cols; };

// Nonempty shapes with k <= max_packed_depth. No ISA or workspace state.
constexpr PackingPlan packing_plan(std::size_t m, std::size_t n, std::size_t k) noexcept {
    // Budget in doubles, including row padding. Round slab limits down to
    // whole tiles. Give any space saved on a narrow axis to the other one.
    static_assert(mc * (max_packed_depth + 8) <= packing_capacity / 2 && nc * max_packed_depth <= packing_capacity / 2);
    const auto stride = round_up(k, 8) + 8;
    const auto initial = packing_capacity / 2 / stride / mc * mc;
    const auto max_cols = (packing_capacity - round_up(std::min(m, initial), mc) * stride) / k / nc * nc;
    const auto cols = std::min(n, max_cols);
    const auto max_rows = (packing_capacity - round_up(cols, panel_cols) * k) / stride / mc * mc;
    const auto rows = std::min(m, max_rows);
    return {stride, rows, cols};
}

struct TilePlan {
    std::size_t height, width, across, down, participants, split, tail_width, groups, tasks;
};

template<class T>
constexpr TilePlan tile_plan(std::size_t m, std::size_t n, std::size_t k,
                             bool eligible, bool borrow, std::size_t limit) noexcept {
    const bool compact = std::same_as<T, float> && k <= 128;
    const auto height = m < 64 || (m == 64 && !compact) ? 16u : mc;
    const auto width = n < 64 || (n == 64 && !compact) ? panel_cols : nc;
    const auto across = (n + width - 1) / width;
    const auto down = (m + height - 1) / height;
    constexpr std::size_t grain = std::same_as<T, float> ? 196608 : 147456;
    const auto threads = m * n / std::max<std::size_t>(1, grain / k);
    const auto tiles = across * down;
    const auto participants = std::min({threads, tiles, limit});
    // Keep full cache tiles in the bulk. As the queue drains, give a
    // delayed worker fewer rows and, for long reductions, fewer panels.
    const auto split = participants > 1 && height == mc && (tiles >= 2 * participants || eligible || borrow)
        ? tiles - participants : tiles;
    const auto tail_width = (eligible || borrow) && k >= 512 ?
        std::min(width, k >= 1024 ? panel_cols : 2 * panel_cols) : width;
    const auto groups = width / tail_width;
    const auto tasks = split + 4 * groups * (tiles - split);
    return {height, width, across, down, participants, split, tail_width, groups, tasks};
}

}  // namespace radix::linalg::detail::simd
