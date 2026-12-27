#pragma once

#include <radix/gpu/array.hpp>
#include <radix/core/reduction.hpp>
#include <optional>
#include <span>

namespace radix::gpu {

[[nodiscard]] Array reduce_mask(const View&, const std::optional<Axes>& axes, bool keep, bool every);
void reduce_into(const View& src, Reduction op, const std::optional<Axes>& axes, bool keepdims,
                 const View& dst);
[[nodiscard]] Array reduce(const View& src, Reduction op, const std::optional<Axes>& axes, bool keepdims);
[[nodiscard]] Array reduce(const Array& src, Reduction op, const std::optional<Axes>& axes, bool keepdims);

// Both vectors must have matching storage. Returns one host scalar.
void dot(const View& a, const View& b, std::span<std::byte> dst, bool conjugate = false);
void matmul_into(const View& a, const View& b, const View& result);
void dot(const Array& a, const Array& b, std::span<std::byte> dst);
[[nodiscard]] Array matmul(const Array& a, const Array& b);
// Compensated partials on device, with final rounding and exceptional
// replay on the host. Destination is host memory in the input precision.
void sum(const View& src, const std::optional<Axes>& axes, bool keepdims, std::span<std::byte> dst);
void sum(const Array& src, const std::optional<Axes>& axes, bool keepdims, std::span<std::byte> dst);

} // namespace radix::gpu
