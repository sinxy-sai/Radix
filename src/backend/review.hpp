#pragma once
#include "driver.hpp"

namespace radix::gpu::review {

// Device kernels hand off bounded partials or a compact list of uncertain
// cells. Only this layer may request the original terms for exact replay.
void sum(const View& src, const ReductionPlan&, std::size_t groups, const Array& parts,
         std::span<std::byte> dst);
void dot(const Array& left, const Array& right, const Array& parts, std::span<std::byte> dst);
void matrix(const Array& left, const Array& right, Array& dst, const Array& ids,
            const source::Product& plan, std::size_t count);

}  // namespace radix::gpu::review
