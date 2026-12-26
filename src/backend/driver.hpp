#pragma once
#include <radix/gpu.hpp>
#include <mutex>

namespace radix::gpu {

enum class ApiKind { opencl, cuda, hip, metal };
using Memory = std::shared_ptr<void>;

// Drivers own contexts, queues and compiled modules. All submissions to one
// driver are ordered. Buffer deleters may run on any caller thread.
struct Driver {
    const ApiKind api_kind;
    Device desc{};
    std::mutex mutex;
    explicit Driver(ApiKind kind) : api_kind(kind) {}
    virtual ~Driver() = default;
    virtual Memory allocate(std::size_t bytes) = 0;
    virtual void write(void*, std::span<const std::byte>) = 0;
    virtual void read(void*, std::span<std::byte>) = 0;
    virtual void synchronize() = 0;
    virtual void launch(const std::string& source, std::span<void* const> params,
                        std::size_t count, unsigned block) = 0;
};

using Drivers = std::vector<std::unique_ptr<Driver>>;
void discover_opencl(Drivers&);
void discover_cuda(Drivers&);
void discover_hip(Drivers&);
void discover_metal(Drivers&);

inline bool complex_type(DType type) { return type == DType::complex64 || type == DType::complex128; }
inline bool wide_type(DType type) { return type == DType::float64 || type == DType::complex128; }

namespace source {
std::string program(ApiKind, const tensor::Program&, std::span<const Array>, const Shape&);
std::string reduction(ApiKind, const ReductionPlan&, DType, unsigned block, std::size_t groups, bool fp64);
std::string component(ApiKind, DType, bool phase, std::size_t count);
std::string cast(ApiKind, DType from, DType to, std::size_t count);
std::string matmul(ApiKind, DType, std::size_t m, std::size_t k, std::size_t n, bool fp64);
}  // namespace source
}  // namespace radix::gpu
