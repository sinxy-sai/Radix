#pragma once
#include "driver.hpp"

namespace radix::gpu::review {

inline constexpr std::size_t page_budget = 8u << 20;

// Device kernels hand off bounded partials or a compact list of uncertain
// cells. Only this layer may request the original terms for exact replay.
void sum(const View& src, const ReductionPlan&, std::size_t groups, const Array& parts,
         std::span<std::byte> dst, std::size_t first);
void dot(const View& left, const View& right, const Array& parts, std::span<std::byte> dst, bool conjugate);
void matrix(const View& left, const View& right, const View& dst, const Array& ids,
            const source::Product& plan, std::size_t count);

}  // namespace radix::gpu::review
