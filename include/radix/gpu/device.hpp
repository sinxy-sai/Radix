#pragma once

#include <radix/core/program.hpp>
#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace radix::gpu {

struct Device {
    std::string name, vendor;
    std::size_t bytes;
    unsigned compute_units;
    bool fp64, accurate_divide;
    std::string backend;
};

// Discovery and initialization are lazy. A CPU-only installation returns
// no devices, and an explicit request for an unavailable GPU raises.
[[nodiscard]] std::vector<Device> devices();
struct BackendStatus {
    std::string backend;
    bool built;
    std::size_t available;
    std::string reason;
};
[[nodiscard]] std::vector<BackendStatus> backend_status();
struct Capability {
    bool supported;
    std::string_view reason, implementation;
    std::string_view result = "device", review = "none";
};
[[nodiscard]] Capability capability(int device, tensor::Operation op, DType compute);
[[nodiscard]] Capability capability(int device, std::string_view name, DType compute);
// Eligible route before a possible driver rejection of the embedded PTX.
[[nodiscard]] std::string_view route(int device, std::string_view name, DType compute, bool flat);
struct Statistics {
    std::size_t launches{}, static_launches{}, compilations{}, synchronizations{};
    std::size_t copies{}, read_bytes{}, written_bytes{}, host_reviews{}, replayed{};
    std::size_t parameter_bytes{}; // Included in written_bytes, excludes input data.
    bool cuda_static{};
};
[[nodiscard]] Statistics statistics(int device);
[[nodiscard]] bool supports(int device, tensor::Operation op, DType compute);
void synchronize(int device);

struct PoolInfo {
    std::size_t cached_bytes{}, limit_bytes{}, hits{}, misses{};
};
[[nodiscard]] PoolInfo pool_info(int device);
void clear_cache(int device);
void set_cache_limit(int device, std::size_t bytes);

} // namespace radix::gpu
